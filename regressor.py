import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable

import utility.data_preparation as data_preparation
import utility.model_bases as model


def classifier_cache_path(opt, seed):
    source_dataset = opt.zstfrom if getattr(opt, "zst", True) else opt.dataset
    return (
        f"{opt.rootpath}/models/base-classifiers/"
        f"{source_dataset}_{opt.image_embedding}_seed{seed}_clr{opt.classifier_lr}_nep{opt.classifier_nepoch}"
    )


class REGRESSOR:
    def __init__(
        self,
        _train_X,
        _train_Y,
        data_loader,
        _nclass,
        _cuda,
        seedinfo,
        train_base=False,
        _lr=0.001,
        _beta1=0.9,
        _nepoch=100,
        _batch_size=16,
        _embed_dim=1000,
        _num_layers=2,
        opt=None,
    ):
        self.train_X = _train_X
        self.train_Y = _train_Y

        self.test_seen_feature = data_loader.test_seen_feature
        self.test_seen_label = data_loader.test_seen_label
        self.test_unseen_feature = data_loader.test_unseen_feature
        self.test_unseen_label = data_loader.test_unseen_label

        self.seenclasses = data_loader.seenclasses
        self.unseenclasses = data_loader.unseenclasses
        self.partial_source_class_indices = getattr(data_loader, "partial_source_class_indices", None)
        self.partial_target_local_classes = getattr(data_loader, "partial_target_local_classes", None)
        self.expansion_source_to_target_indices = getattr(
            data_loader, "expansion_source_to_target_indices", None
        )
        self.expansion_shared_target_indices = getattr(
            data_loader, "expansion_shared_target_indices", None
        )
        self.expansion_private_target_indices = getattr(
            data_loader, "expansion_private_target_indices", None
        )

        self.batch_size = _batch_size
        self.nepoch = _nepoch
        self.nclass = _nclass
        self.embed_dim = _embed_dim
        self.num_layers = _num_layers
        self.input_dim = _train_X.size(1)
        self.cuda = _cuda
        self.model = model.LINEAR(self.input_dim, len(self.seenclasses))
        self.model.apply(data_preparation.weights_init)
        self.criterion = nn.CrossEntropyLoss()

        self.opt = opt
        self.seedinfo = seedinfo
        self.attribute_new = data_loader.attribute_f

        self.input = torch.FloatTensor(_batch_size, self.input_dim)
        self.label = torch.LongTensor(_batch_size)

        self.lr = _lr
        self.beta1 = _beta1
        self.calc_entropy = False
        self.optimizer_classifier = optim.Adam(
            self.model.parameters(),
            lr=self.opt.classifier_lr,
            betas=(self.opt.classifier_beta1, 0.999),
        )

        if self.cuda:
            self.model.cuda()
            self.criterion.cuda()
            self.input = self.input.cuda()
            self.label = self.label.cuda()

        self.index_in_epoch = 0
        self.epochs_completed = 0
        self.ntrain = self.train_X.size(0)

        if not train_base:
            if hasattr(self.opt, "current_base_classifier_model"):
                best_model = self.opt.current_base_classifier_model
            else:
                best_model = torch.load(
                    classifier_cache_path(self.opt, self.seedinfo), weights_only=False
                )
            self.model = best_model
            self.target_weights = torch.cat(
                (best_model.fc.weight.data, torch.unsqueeze(best_model.fc.bias.data, 1)), 1
            )
            self.ref_norm = torch.norm(self.target_weights, dim=-1).mean()

    def transfer_eval_spec(self):
        """Return target labels, evaluation class indices, and matching source output columns."""
        if getattr(self.opt, "partial_da", False):
            if self.partial_source_class_indices is None:
                raise RuntimeError("Partial-DA class alignment was not initialized.")
            target_local_classes = self.partial_target_local_classes
            labels = data_preparation.map_label(self.test_unseen_label, target_local_classes)
            evaluation_classes = torch.arange(len(target_local_classes), dtype=torch.long)
            return labels, evaluation_classes, self.partial_source_class_indices

        target_local_classes = self.unseenclasses - len(self.seenclasses)
        labels = data_preparation.map_label(self.test_unseen_label, target_local_classes)
        evaluation_classes = data_preparation.map_label(target_local_classes, target_local_classes)
        return labels, evaluation_classes, target_local_classes

    def predict_model_logits(self, eval_model, test_X):
        """Return CPU logits for a classifier module."""
        eval_model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, test_X.size(0), self.batch_size):
                end = min(test_X.size(0), start + self.batch_size)
                batch = test_X[start:end]
                if self.cuda:
                    batch = batch.cuda()
                outputs.append(eval_model(Variable(batch)).detach().cpu())
        return torch.cat(outputs, dim=0)

    def category_expansion_metrics_from_logits(self, logits, source_head, source_logits=None):
        """Evaluate 3-to-5 open-set transfer predictions in the target class space."""
        if self.expansion_source_to_target_indices is None:
            raise RuntimeError("Category-expansion class alignment was not initialized.")

        labels = self.test_unseen_label.detach().cpu().long()
        predicted = logits.detach().cpu().argmax(dim=1).long()
        if source_head:
            if logits.size(1) != len(self.expansion_source_to_target_indices):
                raise ValueError(
                    f"Expected {len(self.expansion_source_to_target_indices)} source outputs, got {logits.size(1)}."
                )
            predicted = self.expansion_source_to_target_indices[predicted]

        all_classes = torch.arange(len(self.unseenclasses), dtype=torch.long)
        all_acc, all_per_class, prediction_matrix = self.compute_per_class_acc_gzsl(
            labels, predicted, all_classes
        )

        def subset_metric(class_indices):
            mask = torch.zeros(labels.size(0), dtype=torch.bool)
            for class_index in class_indices:
                mask |= labels == class_index
            acc, per_class, _ = self.compute_per_class_acc_gzsl(
                labels[mask], predicted[mask], class_indices
            )
            return acc, per_class

        shared_acc, shared_per_class = subset_metric(self.expansion_shared_target_indices)
        private_acc, private_per_class = subset_metric(self.expansion_private_target_indices)
        open_metrics = self.open_set_metrics_from_logits(
            logits, source_head=source_head, source_logits=source_logits
        )
        return {
            "all": all_acc,
            "shared": shared_acc,
            "private": private_acc,
            "all_per_class": all_per_class,
            "shared_per_class": shared_per_class,
            "private_per_class": private_per_class,
            "prediction_matrix": prediction_matrix,
            **open_metrics,
        }

    def open_set_metrics_from_logits(self, target_logits, source_head, source_logits=None):
        """Evaluate open-set accuracy by grouping target-private classes into an unknown category."""
        labels = self.test_unseen_label.detach().cpu().long()
        shared_indices = self.expansion_shared_target_indices.detach().cpu().long()
        unknown_index = len(shared_indices)

        open_labels = torch.full_like(labels, unknown_index)
        for shared_local_index, target_index in enumerate(shared_indices):
            open_labels[labels == target_index] = shared_local_index

        target_logits = target_logits.detach().cpu()
        if source_head:
            probabilities = torch.softmax(target_logits, dim=1)
            confidence, open_predictions = probabilities.max(dim=1)
            fixed_threshold = float(getattr(self.opt, "unknown_rejection_threshold", -1.0))
            if fixed_threshold >= 0:
                threshold = fixed_threshold
                threshold_mode = "fixed"
            else:
                if source_logits is None:
                    raise ValueError("Automatic unknown rejection requires source-validation logits.")
                source_confidence = torch.softmax(source_logits.detach().cpu(), dim=1).max(dim=1).values
                quantile = float(getattr(self.opt, "unknown_rejection_quantile", 0.05))
                threshold = float(torch.quantile(source_confidence, quantile).item())
                threshold_mode = "source_quantile"
            open_predictions[confidence < threshold] = unknown_index
        else:
            fine_grained_predictions = target_logits.argmax(dim=1)
            open_predictions = torch.full_like(fine_grained_predictions, unknown_index)
            for shared_local_index, target_index in enumerate(shared_indices):
                open_predictions[fine_grained_predictions == target_index] = shared_local_index
            threshold = float("nan")
            threshold_mode = "fine_grained_prediction_collapsed_for_metric_only"

        known_mask = open_labels != unknown_index
        unknown_mask = open_labels == unknown_index
        known_oa = (open_predictions[known_mask] == open_labels[known_mask]).float().mean()
        unknown_acc = (open_predictions[unknown_mask] == unknown_index).float().mean()
        denominator = known_oa + unknown_acc
        harmonic_mean = (
            2 * known_oa * unknown_acc / denominator if denominator.item() > 0 else denominator
        )
        open_accuracy = (open_predictions == open_labels).float().mean()
        return {
            "known_oa": known_oa,
            "unknown_acc": unknown_acc,
            "open_h": harmonic_mean,
            "open_accuracy": open_accuracy,
            "unknown_threshold": threshold,
            "unknown_threshold_mode": threshold_mode,
        }

    def set_category_expansion_metrics(self, logits, source_head, source_logits=None):
        metrics = self.category_expansion_metrics_from_logits(
            logits, source_head, source_logits=source_logits
        )
        self.acc_target = metrics["all"]
        self.acc_zst_unseen = metrics["shared"]
        self.acc_expansion_all = metrics["all"]
        self.acc_expansion_shared = metrics["shared"]
        self.acc_expansion_private = metrics["private"]
        self.acc_open_known = metrics["known_oa"]
        self.acc_open_unknown = metrics["unknown_acc"]
        self.acc_open_h = metrics["open_h"]
        self.acc_open_overall = metrics["open_accuracy"]
        self.unknown_rejection_threshold = metrics["unknown_threshold"]
        self.unknown_rejection_mode = metrics["unknown_threshold_mode"]
        self.acc_unseen_zsl = metrics["all"]
        self.acc_gzsl = metrics["shared"]
        self.acc_seen = metrics["shared"].new_zeros(())
        self.acc_unseen = metrics["shared"]
        self.H = metrics["open_h"]
        return metrics

    def pred_weights_and_val(self, weight_model, daegnn=None):
        """Predict new-area classifier weights and evaluate target performance."""
        attributes_to_regress = self.attribute_new[self.unseenclasses]
        weight_model_device = next(weight_model.parameters()).device
        use_single_ae = getattr(self.opt, "single_autoencoder_baseline", False)
        for n, attribute_vector in enumerate(attributes_to_regress):
            attribute_vector = attribute_vector.to(weight_model_device)[None, :]
            if use_single_ae:
                pred_weights = weight_model(attribute_vector).squeeze()
            else:
                pred_weights = weight_model.predict(attribute_vector).squeeze()
            self.unseen_model.fc.weight.data[n, :] = pred_weights[: self.input_dim]
            self.unseen_model.fc.bias.data[n] = pred_weights[self.input_dim]
            self.ext_model.fc.weight.data[len(self.seenclasses) + n, :] = pred_weights[: self.input_dim]
            self.ext_model.fc.bias.data[len(self.seenclasses) + n] = pred_weights[self.input_dim]

        # wDAE-GNN post-refinement over seen + predicted unseen weights
        if daegnn is not None:
            self.ref_weights = torch.cat(
                (self.ext_model.fc.weight.data, torch.unsqueeze(self.ext_model.fc.bias.data, 1)), 1
            ).unsqueeze(0)
            pred_weights = daegnn(self.ref_weights).squeeze()
            self.unseen_model.fc.weight.data[:, :] = pred_weights[len(self.seenclasses) :, : self.input_dim]
            self.unseen_model.fc.bias.data[:] = pred_weights[len(self.seenclasses) :, self.input_dim]
            self.ext_model.fc.weight.data[:, :] = pred_weights[:, : self.input_dim]
            self.ext_model.fc.bias.data[:] = pred_weights[:, self.input_dim]

        return self.val_zst()

    def compute_per_class_acc_gzsl(self, test_label, predicted_label, target_classes):
        acc_total = 0
        acc_per_class = []
        prediction_matrix = torch.zeros((len(target_classes), len(target_classes)))
        for i in target_classes:
            idx = test_label == i
            acc = torch.sum(test_label[idx] == predicted_label[idx]) / torch.sum(idx)
            acc_per_class.append(acc)
            acc_total += acc
        acc_total /= target_classes.size(0)
        acc_per_class = torch.stack(acc_per_class)
        return acc_total, acc_per_class, prediction_matrix

    def val_model(self, eval_model, test_X, test_label, target_classes, calc_entropy=False):
        start = 0
        ntest = test_X.size(0)
        predicted_label = torch.LongTensor(test_label.size())
        for _ in range(0, ntest, self.batch_size):
            end = min(ntest, start + self.batch_size)
            batch = test_X[start:end].cuda() if self.cuda else test_X[start:end]
            output = eval_model(Variable(batch))
            _, predicted_label[start:end] = torch.max(output.data, 1)
            start = end
        acc, _, _ = self.compute_per_class_acc_gzsl(test_label, predicted_label, target_classes)
        return acc

    def _run_source_free_test_time_calibration(
        self,
        alpha=0.5,
        tau_z=1.0,
        knn_k=10,
        knn_gamma=0.5,
        beta_z=0.8,
        reg=0.05,
        steps=50,
        temp_q=2.0,
    ):
        """Source-free test-time calibration for prior-knowledge baseline (ICIS)."""
        device = self.unseen_model.fc.weight.device
        X_t = self.test_unseen_feature.to(device).float()
        Nt = X_t.size(0)
        if Nt < 2:
            return
        Cn = self.unseen_model.fc.weight.size(0)
        Xt_aug = torch.cat([X_t, torch.ones(Nt, 1, device=device, dtype=X_t.dtype)], dim=1)
        W_init = torch.cat(
            [self.unseen_model.fc.weight.data, self.unseen_model.fc.bias.data.unsqueeze(1)], dim=1
        ).detach()

        with torch.no_grad():
            Z0 = Xt_aug @ W_init.T
            Z0_raw = Z0 / Z0.std().clamp(min=1e-6)
            Z0_z = (Z0 - Z0.mean(dim=0, keepdim=True)) / Z0.std(dim=0, keepdim=True).clamp(min=1e-6)
            Z0_cal = beta_z * Z0_z + (1.0 - beta_z) * Z0_raw

            Xu = F.normalize(torch.sign(X_t) * X_t.abs().sqrt(), dim=-1)
            Xc = F.normalize(Xu - Xu.mean(dim=0, keepdim=True), dim=-1)

            probs = F.softmax(Z0_cal / tau_z, dim=-1)
            if knn_k > 0:
                k_eff = min(knn_k, max(1, Nt - 1))
                sim = Xc @ Xc.T
                sim.fill_diagonal_(-1e9)
                kv, ki = sim.topk(k_eff, dim=-1)
                kw = F.softmax(kv / 0.1, dim=-1)
                probs = (1.0 - knn_gamma) * probs + knn_gamma * (probs[ki] * kw.unsqueeze(-1)).sum(dim=1)

            ent = -(probs * probs.clamp(min=1e-7).log()).sum(dim=-1) / math.log(max(2, Cn))
            conf = (1.0 - ent).clamp(min=0.05)
            pw = probs * conf.unsqueeze(1)
            protos = F.normalize((pw.T @ Xc) / pw.sum(dim=0, keepdim=True).T.clamp(min=1e-6), dim=-1)
            Z_proto = (Xc @ protos.T) / 0.1
            Z_proto_cal = (Z_proto - Z_proto.mean(dim=0, keepdim=True)) / Z_proto.std(
                dim=0, keepdim=True
            ).clamp(min=1e-6)
            Z_out = (1.0 - alpha) * Z0_cal + alpha * Z_proto_cal
            q = F.softmax(Z_out * temp_q, dim=-1)

        W_cal = nn.Parameter(W_init.clone())
        opt_cal = optim.Adam([W_cal], lr=1e-2, weight_decay=1e-4)
        W_ref = F.normalize(W_init, dim=-1)
        for _ in range(steps):
            opt_cal.zero_grad()
            logits = Xt_aug @ W_cal.T
            loss = -(q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss = loss + reg * (1.0 - F.cosine_similarity(W_cal, W_ref, dim=-1)).mean()
            loss.backward()
            opt_cal.step()

        with torch.no_grad():
            self.unseen_model.fc.weight.data.copy_(W_cal.data[:, :-1])
            self.unseen_model.fc.bias.data.copy_(W_cal.data[:, -1])
            self.ext_model.fc.weight.data[len(self.seenclasses) :, :].copy_(W_cal.data[:, :-1])
            self.ext_model.fc.bias.data[len(self.seenclasses) :].copy_(W_cal.data[:, -1])

    def val_zst(self):
        if not getattr(self, "use_isr_cta", False) and getattr(self.opt, "sf_ttc", True):
            self._run_source_free_test_time_calibration()

        if getattr(self.opt, "category_expansion", False):
            logits = self.predict_model_logits(self.unseen_model, self.test_unseen_feature)
            metrics = self.set_category_expansion_metrics(logits, source_head=False)
            return metrics["all"], metrics["shared"]

        target_local = self.unseenclasses - len(self.seenclasses)
        acc_target = self.val_model(
            self.unseen_model,
            self.test_unseen_feature,
            data_preparation.map_label(self.test_unseen_label, target_local),
            data_preparation.map_label(target_local, target_local),
        )
        return acc_target, acc_target.new_zeros(())
