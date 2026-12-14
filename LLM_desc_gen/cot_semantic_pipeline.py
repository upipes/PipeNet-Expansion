"""Physics-Informed Three-Module Chain-of-Thought (CoT) Semantic Generation & Embedding Pipeline.

Implements the Physics-informed Knowledge Generation (PKG) pipeline:
  - Module 1: Subsurface Condition and Mechanism Reasoning
      Observable Information -> Causal Soil/Water/Layer Inference
      -> Uncertainty Calibration -> GPR Imaging Mechanisms
  - Module 2: Physics-Informed Multi-View Description Generation
      Multi-View Inputs -> Physics-Informed Response Synthesis
      -> Two-Layer Physics Consistency Self-Check (with targeted revision loop)
      -> Verified Descriptions
  - Module 3: Cross-Area Intervention Description Generation
      Area Differences & Class Pairs -> [C] Cross-Area Confusion Analysis
      -> Selected Distinguishing View -> [R] Intervention Effect Reasoning
      -> [I] Controlled Single-View Substitution
      -> Intervention Consistency Check (with revision loop)
      -> Verified Intervention Descriptions
  - Neural Text Embedding Extraction:
      Encodes verified multi-view class descriptions (O, N) and cross-area
      intervention descriptions (N_tilde) using SBERT.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from LLM_desc_gen.LLM import chatLLM
from utility.utils import mkdirp, read_lines, save_json


DIAGNOSTIC_VIEWS = [
    "[Geometric Form]-[Dominant Shape]",
    "[Structural Context]-[Interaction Type]",
    "[Signal Amplitude]-[Reflection Strength]",
    "[Spatial Scale]-[Feature Footprint]",
    "[Reflection Continuity]-[Signal Coherence]",
    "[Physical Origin]-[Anomaly Source]",
    "[Image Texture]-[Pattern Uniformity]",
    "[Dimensionality]-[Feature Expression]",
    "[Stratigraphic Relationship]-[Layer Interaction]",
    "[Waveform Signature]-[Signal Complexity]",
]

CLASS_PHYSICS_PRIORS = {
    "cavity": (
        "Localized underground hollow or void beneath the road structure filled with air "
        "(or partial air/rubble), creating strong dielectric contrast relative to surrounding soil."
    ),
    "crack": (
        "Narrow sub-horizontal or inclined fracture/split within a compact pavement or base layer, "
        "typically air-filled with sharp thin dielectric interfaces."
    ),
    "loose": (
        "Poorly compacted, high-porosity, low-density soil zone with irregular air-soil mixtures "
        "and heterogeneous local dielectric permittivity."
    ),
    "normal": (
        "Undisturbed, well-compacted subsurface road and subgrade structure without localized "
        "structural anomalies or buried discrete objects."
    ),
    "pipeline": (
        "Cylindrical buried utility conduit (metallic or non-metallic pipe) beneath the pavement "
        "presenting a compact localized curved cross-section."
    ),
}

# Strictly observable site, climate/environment, and GPR radar setup metadata (NO target labels)
DATASET_PROFILES: Dict[str, Dict] = {
    "Road": {
        "display_name": "GPR-Road",
        "classes": ["cavity", "crack", "loose", "normal", "pipeline"],
        "observable_info": {
            "surface_type": "Mixed concrete, asphalt, and unpaved road surfaces",
            "climate_and_environment": (
                "Diverse urban, suburban, and rural road corridors with variable surface sealing "
                "and direct moisture exposure on unpaved sections"
            ),
            "radar_setup": (
                "GSSI SIR-30 ground penetrating radar system operating over a broad frequency range "
                "of 50-600 MHz, 512 samples per trace, 70 ns time window"
            ),
            "processing_notes": "Multi-frequency wideband B-scan profiles spanning shallow pavement to medium subgrade depth",
        },
    },
    "SD": {
        "display_name": "GPR-SD",
        "classes": ["cavity", "crack", "loose", "normal", "pipeline"],
        "observable_info": {
            "surface_type": "Urban concrete and asphalt paved roads",
            "climate_and_environment": (
                "Dense municipal road infrastructure with layered engineered pavement, compacted subbase, "
                "and urban utility corridors subject to seasonal moisture variation"
            ),
            "radar_setup": (
                "Ground penetrating radar antennas operating at 200-400 MHz center frequencies "
                "with a 97 ns time window"
            ),
            "processing_notes": "Standard MATGPR preprocessing workflow including ground-wave removal and time-varying gain compensation",
        },
    },
    "real_world": {
        "display_name": "GPR-SAM",
        "classes": ["cavity", "crack", "loose", "normal", "pipeline"],
        "observable_info": {
            "surface_type": "Cement concrete and asphalt urban arterial roads",
            "climate_and_environment": (
                "Operational municipal road network with stiff cement/asphalt surface slabs over "
                "layered roadbed materials and variable subgrade compaction"
            ),
            "radar_setup": (
                "GSSI ground penetrating radar system equipped with a 200 MHz low-frequency antenna "
                "favoring deeper penetration and broader spatial footprint"
            ),
            "processing_notes": "Real-world field B-scan acquisitions with 200 MHz wavelength resolution and pronounced pavement-base contrast",
        },
    },
    "open_source": {
        "display_name": "GPR-IRSUV",
        "classes": ["cavity", "normal", "pipeline"],
        "observable_info": {
            "surface_type": "Multi-site civil infrastructure and road surfaces",
            "climate_and_environment": (
                "Field GPR surveys conducted across multiple infrastructure sites in Morocco (2019-2024), "
                "spanning semi-arid to Mediterranean coastal/inland climates with calcareous/sandy subgrade soils"
            ),
            "radar_setup": (
                "Dual-frequency GPR survey antennas operating at 200 MHz and 400 MHz center frequencies"
            ),
            "processing_notes": "Heterogeneous multi-site field B-scan profiles covering utilities and subsurface voids under dry-to-moderate moisture",
        },
    },
}

DEFAULT_REAL_DATASETS = ["Road", "SD", "real_world", "open_source"]


def _extract_json(text: str) -> dict:
    """Robustly extract a JSON object from an LLM response."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty LLM response.")
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt minor repair for trailing commas
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(repaired)


def _strip_label_leakage(text: str, class_name: str, all_classes: List[str]) -> str:
    """Detect if a view text leaks the class label directly (used by deterministic Layer-2 check)."""
    low = text.lower()
    forbidden = [class_name.lower()]
    if class_name.lower() == "pipeline":
        forbidden.append("pipe")
    elif class_name.lower() == "cavity":
        forbidden.append("cavities")
    elif class_name.lower() == "crack":
        forbidden.append("cracks")
    elif class_name.lower() == "loose":
        forbidden.append("looseness")
    hits = [tok for tok in forbidden if re.search(rf"\b{re.escape(tok)}\b", low)]
    return ", ".join(hits)


class PhysicsCoTPipeline:
    """End-to-end 3-Module Physics-Informed CoT generator and neural embedder."""

    def __init__(
        self,
        rootpath: str = ".",
        model_name: str = "gpt-6-luna",
        llm_tag: Optional[str] = None,
        temperature: float = 0.3,
        max_revisions: int = 2,
        max_workers: int = 4,
    ):
        self.rootpath = Path(rootpath)
        self.model_name = model_name
        self.llm_tag = llm_tag or model_name
        self.temperature = temperature
        self.max_revisions = max_revisions
        self.max_workers = max_workers

        self.base_out_dir = self.rootpath / "LLM_query" / "cot_physics" / self.llm_tag
        mkdirp(str(self.base_out_dir / "module1"))
        mkdirp(str(self.base_out_dir / "module2"))
        mkdirp(str(self.base_out_dir / "module3"))

    def _call_json(self, system_prompt: str, user_prompt: str, max_attempts: int = 3) -> dict:
        last_err = None
        for attempt in range(max_attempts):
            temp = self.temperature if attempt == 0 else max(0.1, self.temperature * 0.5)
            llm = chatLLM(system_prompt, temperature=temp)
            prompt_to_send = user_prompt
            if attempt > 0:
                prompt_to_send += (
                    "\n\nIMPORTANT: Your previous response could not be parsed as valid JSON. "
                    "Return ONLY a single valid JSON object with double-quoted keys and strings, "
                    "with no markdown commentary before or after."
                )
            raw = llm.chat(prompt_to_send, model=self.model_name)
            try:
                return _extract_json(raw)
            except Exception as exc:
                last_err = f"{exc} | raw_preview={str(raw)[:200]}"
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed to obtain valid JSON from {self.model_name}: {last_err}")

    # =========================================================================
    # MODULE 1: Physical Environment and Mechanism Reasoning
    # =========================================================================
    def run_module1(self, dataset: str, overwrite: bool = False) -> dict:
        out_path = self.base_out_dir / "module1" / f"{dataset}.json"
        if out_path.exists() and not overwrite:
            return json.loads(out_path.read_text(encoding="utf-8"))

        profile = DATASET_PROFILES[dataset]
        obs = profile["observable_info"]

        # Step 1A: Causal Soil, Water, and Layer Inference
        sys_1a = (
            "You are a senior geophysicist specializing in Ground Penetrating Radar (GPR) "
            "electromagnetic wave propagation and pavement/subsurface engineering. "
            "Follow causal physical reasoning strictly grounded in observable site and radar metadata. "
            "Always output strictly valid JSON."
        )
        user_1a = (
            f"Dataset / Area: {profile['display_name']} (id: {dataset})\n"
            f"Observable Information:\n"
            f"- Surface type: {obs['surface_type']}\n"
            f"- Climate and environment: {obs['climate_and_environment']}\n"
            f"- Radar setup: {obs['radar_setup']}\n"
            f"- Processing notes: {obs['processing_notes']}\n\n"
            "Task (Module 1 - Step 1A: Causal Soil, Water, and Layer Inference):\n"
            "Infer the plausible subsurface physical conditions from the observable site and radar information above. "
            "Reason causally about:\n"
            "1. soil_composition: mineral/engineered roadbed materials, aggregate heterogeneity, dielectric permittivity range.\n"
            "2. water_content_and_conductivity: moisture retention, surface sealing effect on infiltration, bulk conductivity.\n"
            "3. layer_structure: pavement slab, base/subbase interfaces, stratification depth, and horizontal interface contrast.\n"
            "4. causal_reasoning_chain: concise step-by-step causal links from surface/climate/radar -> subsurface state.\n\n"
            "Return strictly valid JSON with keys: "
            '{"soil_composition": str, "water_content_and_conductivity": str, "layer_structure": str, "causal_reasoning_chain": [str, ...]}'
        )
        step1a = self._call_json(sys_1a, user_1a)

        # Step 1B: Uncertainty Calibration & Calibrated Mechanism Grounding
        sys_1b = (
            "You are a GPR physics calibration specialist. Your role is Uncertainty Calibration and "
            "Calibrated Mechanism Grounding: explicitly separate directly observed conditions from "
            "conditional (uncertain) subsurface inferences, and derive calibrated GPR imaging mechanisms "
            "(local wave velocity, attenuation, scattering, and interface reflection). "
            "Always output strictly valid JSON."
        )
        user_1b = (
            f"Dataset / Area: {profile['display_name']} (id: {dataset})\n"
            f"Directly Observed Information:\n{json.dumps(obs, indent=2)}\n\n"
            f"Step 1A Inferred Subsurface Conditions:\n{json.dumps(step1a, indent=2)}\n\n"
            "Task (Module 1 - Step 1B: Uncertainty Calibration & GPR Imaging Mechanisms):\n"
            "1. observed_conditions: list of certain facts directly given by site/radar setup.\n"
            "2. conditional_subsurface_states: list of inferred subsurface properties with explicit uncertainty qualifiers "
            "(e.g., 'likely moderate-to-low moisture under dry climate, locally variable near joints').\n"
            "3. gpr_imaging_mechanisms: object with exact keys:\n"
            "   - local_wave_velocity: typical EM wave velocity range and impact on two-way travel time and hyperbolic curvature.\n"
            "   - signal_attenuation_and_penetration: frequency- and moisture-dependent attenuation, depth decay, and ringing/gain behavior.\n"
            "   - background_scattering_and_clutter: texture, granular/backfill clutter level, and SNR characteristics.\n"
            "   - interface_reflection_and_polarity: pavement-base horizontal banding, dielectric contrast polarity, and resolution.\n"
            "   - calibrated_mechanism_summary: 3-4 sentence crisp geophysical summary distinguishing this area's B-scan imaging regime.\n\n"
            "Return strictly valid JSON with keys: "
            '{"observed_conditions": [str, ...], "conditional_subsurface_states": [str, ...], "gpr_imaging_mechanisms": {...}}'
        )
        step1b = self._call_json(sys_1b, user_1b)

        result = {
            "dataset": dataset,
            "display_name": profile["display_name"],
            "model": self.model_name,
            "observable_info": obs,
            "subsurface_condition_inference": step1a,
            "uncertainty_calibration": {
                "observed_conditions": step1b.get("observed_conditions", []),
                "conditional_subsurface_states": step1b.get("conditional_subsurface_states", []),
            },
            "gpr_imaging_mechanisms": step1b.get("gpr_imaging_mechanisms", {}),
        }
        save_json(str(out_path), result)
        print(f"[Module 1] Completed {dataset} ({profile['display_name']})", flush=True)
        return result

    # =========================================================================
    # MODULE 2: Physics-Guided Multi-View Description Generation
    # =========================================================================
    def _synthesize_class_views(
        self,
        dataset: str,
        class_name: str,
        module1_data: dict,
        views_to_generate: List[str],
        existing_views: Optional[Dict[str, str]] = None,
        revision_feedback: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        profile = DATASET_PROFILES[dataset]
        all_classes = profile["classes"]
        mech = module1_data["gpr_imaging_mechanisms"]
        obs = module1_data["observable_info"]
        prior = CLASS_PHYSICS_PRIORS[class_name]

        sys_2a = (
            "You are a GPR B-scan electromagnetic imaging physicist. "
            "Synthesize concise, high-precision, purely physical B-scan response descriptions across diagnostic views "
            "conditioned on the calibrated imaging mechanisms of the specific survey area. "
            "CRITICAL RULE (NO LABEL LEAKAGE): Do NOT mention the target class name or its synonyms "
            "(such as cavity, void, crack, fracture, loose, normal, pipeline, pipe) inside the view descriptions; "
            "describe ONLY observable electromagnetic and B-scan visual/signal cues (hyperbolic arc curvature, "
            "phase polarity, reflection amplitude, horizontal continuity, diffraction tails, attenuation shadow, "
            "speckle texture, stratigraphic break, etc.). Always output strictly valid JSON."
        )

        views_bullet = "\n".join([f"- {v}" for v in views_to_generate])
        revision_block = ""
        if existing_views and revision_feedback:
            revision_block = (
                "\nTARGETED REVISION MODE:\n"
                "The Two-Layer Physics Consistency Self-Check flagged the following views for revision. "
                "Keep all other views conceptually distinct and fix ONLY the listed issues:\n"
                f"Existing non-conflicting views (for cross-view independence reference):\n"
                f"{json.dumps({k: v for k, v in existing_views.items() if k not in views_to_generate}, indent=2)}\n"
                f"Flagged issues to fix:\n{json.dumps(revision_feedback, indent=2)}\n"
            )

        user_2a = (
            f"Area: {profile['display_name']} (id: {dataset})\n"
            f"Radar & Surface: {obs['surface_type']} | {obs['radar_setup']}\n"
            f"Calibrated GPR Imaging Mechanisms (from Module 1):\n{json.dumps(mech, indent=2)}\n\n"
            f"Target Category (for physical grounding only — DO NOT repeat this word in outputs): {class_name}\n"
            f"Physical Target Prior: {prior}\n"
            f"Other competing categories in this area: {[c for c in all_classes if c != class_name]}\n"
            f"{revision_block}\n"
            f"Generate strictly physical B-scan response descriptions (2-3 dense sentences each, 35-65 words) "
            f"explicitly reflecting how {profile['display_name']}'s specific wave velocity, antenna bandwidth, "
            f"attenuation, and clutter shape the B-scan pattern for EACH requested view:\n"
            f"{views_bullet}\n\n"
            "Requirements:\n"
            "1. Every view must focus strictly on its own diagnostic dimension (no redundant boilerplate across views).\n"
            "2. Explicitly tie observable B-scan cues to this area's calibrated EM mechanisms (velocity, frequency, attenuation, clutter).\n"
            "3. Zero label leakage: NEVER output the words "
            f"{', '.join(all_classes + ['pipe', 'void', 'fracture'])}.\n\n"
            "Return strictly valid JSON mapping each requested view name verbatim to its description string."
        )
        raw_out = self._call_json(sys_2a, user_2a)
        merged = dict(existing_views or {})
        for v in views_to_generate:
            if v in raw_out and isinstance(raw_out[v], str) and raw_out[v].strip():
                merged[v] = raw_out[v].strip()
        return merged

    def _self_check_class_views(
        self,
        dataset: str,
        class_name: str,
        module1_data: dict,
        view_map: Dict[str, str],
    ) -> dict:
        profile = DATASET_PROFILES[dataset]
        all_classes = profile["classes"]
        mech = module1_data["gpr_imaging_mechanisms"]

        # Deterministic pre-check for label leakage or missing views
        det_issues = {}
        for v in ["global"] + DIAGNOSTIC_VIEWS:
            txt = view_map.get(v, "")
            if not txt:
                det_issues[v] = "Missing view description."
                continue
            leak = _strip_label_leakage(txt, class_name, all_classes)
            if leak:
                det_issues[v] = f"Layer-2 label leakage detected (forbidden term: {leak}). Rewrite using purely physical B-scan cues."

        sys_2b = (
            "You are a strict GPR physics verification auditor performing Two-Layer Consistency Verification:\n"
            "  Layer 1 (Electromagnetic Consistency): verify each view's amplitude, phase, velocity/hyperbola geometry, "
            "attenuation, and clutter claims are physically consistent with the area's calibrated imaging mechanisms.\n"
            "  Layer 2 (Cross-View Independence & No Label Leakage): verify each view focuses exclusively on its assigned "
            "diagnostic dimension without copying other views and without leaking target class names.\n"
            "Be rigorous but fair: flag only genuine physical contradictions, cross-view duplication, or label leakage. "
            "Always output strictly valid JSON."
        )
        user_2b = (
            f"Area: {profile['display_name']} (id: {dataset})\n"
            f"Calibrated GPR Imaging Mechanisms:\n{json.dumps(mech, indent=2)}\n\n"
            f"Synthesized Multi-View Descriptions to Verify:\n{json.dumps(view_map, indent=2)}\n\n"
            "Return strictly valid JSON with keys:\n"
            "{\n"
            '  "overall_pass": true/false,\n'
            '  "conflicting_views": ["view_name", ...],\n'
            '  "issues": {"view_name": "concise physical or independence defect and how to fix it"}\n'
            "}\n"
            "If all views are electromagnetically consistent, cross-view independent, and free of label leakage, "
            'return {"overall_pass": true, "conflicting_views": [], "issues": {}}.'
        )
        audit = self._call_json(sys_2b, user_2b)
        conflicting = list(audit.get("conflicting_views", []))
        issues = dict(audit.get("issues", {}))

        # Merge deterministic leakage/missing flags
        for v, msg in det_issues.items():
            if v not in conflicting:
                conflicting.append(v)
            issues[v] = f"{issues[v]} | {msg}" if v in issues else msg

        valid_views = set(["global"] + DIAGNOSTIC_VIEWS)
        conflicting = [v for v in conflicting if v in valid_views]
        overall_pass = (len(conflicting) == 0)
        return {
            "overall_pass": overall_pass,
            "conflicting_views": conflicting,
            "issues": {v: issues.get(v, "Needs targeted physical revision.") for v in conflicting},
        }

    def _run_module2_for_class(self, dataset: str, class_name: str, module1_data: dict) -> dict:
        all_views = ["global"] + DIAGNOSTIC_VIEWS
        view_map = self._synthesize_class_views(dataset, class_name, module1_data, all_views)
        history = []

        for rev_idx in range(self.max_revisions + 1):
            audit = self._self_check_class_views(dataset, class_name, module1_data, view_map)
            history.append({"round": rev_idx, "audit": audit})
            if audit["overall_pass"] or rev_idx == self.max_revisions:
                break
            view_map = self._synthesize_class_views(
                dataset=dataset,
                class_name=class_name,
                module1_data=module1_data,
                views_to_generate=audit["conflicting_views"],
                existing_views=view_map,
                revision_feedback=audit["issues"],
            )

        # Final safeguard: ensure every view exists
        for v in all_views:
            if not view_map.get(v):
                view_map[v] = view_map.get("global", f"Localized B-scan electromagnetic response in {dataset}.")

        return {
            "class_name": class_name,
            "verified_views": view_map,
            "verification_history": history,
            "verified_pass": history[-1]["audit"]["overall_pass"],
        }

    def run_module2(self, dataset: str, module1_data: dict, overwrite: bool = False) -> dict:
        out_path = self.base_out_dir / "module2" / f"{dataset}.json"
        if out_path.exists() and not overwrite:
            return json.loads(out_path.read_text(encoding="utf-8"))

        profile = DATASET_PROFILES[dataset]
        classes = profile["classes"]
        class_results: Dict[str, dict] = {}

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(classes))) as pool:
            futs = {
                pool.submit(self._run_module2_for_class, dataset, cname, module1_data): cname
                for cname in classes
            }
            for fut in as_completed(futs):
                cname = futs[fut]
                class_results[cname] = fut.result()

        ordered = [class_results[c] for c in classes]
        result = {
            "dataset": dataset,
            "display_name": profile["display_name"],
            "model": self.model_name,
            "views": ["global"] + DIAGNOSTIC_VIEWS,
            "classes": classes,
            "class_descriptions": ordered,
        }
        save_json(str(out_path), result)

        # Mirror legacy multi-view text files for compatibility with f_desc_gen.py
        legacy_dir = self.rootpath / "LLM_query" / "multi_view" / dataset / f"{self.llm_tag}_view"
        mkdirp(str(legacy_dir))
        for view in ["global"] + DIAGNOSTIC_VIEWS:
            lines = [
                f"{idx + 1}. {item['class_name']}: {item['verified_views'][view]}"
                for idx, item in enumerate(ordered)
            ]
            (legacy_dir / f"{view}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        pass_cnt = sum(1 for item in ordered if item["verified_pass"])
        print(
            f"[Module 2] Completed {dataset} ({len(classes)} classes x 11 views, self-check pass={pass_cnt}/{len(classes)})",
            flush=True,
        )
        return result

    # =========================================================================
    # MODULE 3: Cross-Area Intervention Description Generation
    # =========================================================================
    def run_module3(
        self,
        source_dataset: str,
        target_dataset: str,
        m1_src: dict,
        m1_tgt: dict,
        m2_tgt: dict,
        overwrite: bool = False,
    ) -> dict:
        out_path = self.base_out_dir / "module3" / f"{source_dataset}_to_{target_dataset}.json"
        if out_path.exists() and not overwrite:
            return json.loads(out_path.read_text(encoding="utf-8"))

        src_prof = DATASET_PROFILES[source_dataset]
        tgt_prof = DATASET_PROFILES[target_dataset]
        tgt_classes = tgt_prof["classes"]
        tgt_views_by_class = {
            item["class_name"]: item["verified_views"] for item in m2_tgt["class_descriptions"]
        }

        # Step 3A [C]: Cross-Area Confusion Analysis -> select confusable pair + ONE distinguishing view per target class
        sys_3a = (
            "You are a GPR cross-area transfer analyst performing Cross-Area Confusion Analysis (Module 3 - C). "
            "Compare the original-area and new-area subsurface imaging mechanisms to identify which pairs of "
            "new-area classes become most easily confused under cross-area shift, and select EXACTLY ONE "
            "distinguishing diagnostic view per target class that governs separation. Always output strictly valid JSON."
        )
        user_3a = (
            f"Original Area (O): {src_prof['display_name']} ({source_dataset})\n"
            f"Original Area Imaging Mechanisms:\n{json.dumps(m1_src['gpr_imaging_mechanisms'], indent=2)}\n\n"
            f"New Area (N): {tgt_prof['display_name']} ({target_dataset})\n"
            f"New Area Imaging Mechanisms:\n{json.dumps(m1_tgt['gpr_imaging_mechanisms'], indent=2)}\n\n"
            f"New-Area Classes: {tgt_classes}\n"
            f"Available Diagnostic Views (choose strictly from this list of 10 views):\n"
            f"{json.dumps(DIAGNOSTIC_VIEWS, indent=2)}\n\n"
            f"New-Area Global Summaries:\n"
            f"{json.dumps({c: tgt_views_by_class[c]['global'] for c in tgt_classes}, indent=2)}\n\n"
            "For EACH class c in New-Area Classes:\n"
            "1. Identify its single most confusable OTHER class paired_class != c in the new area under the O -> N shift.\n"
            "2. Select EXACTLY ONE distinguishing_view from the 10 diagnostic views above.\n"
            "3. Explain the cross-area confusion mechanism concisely.\n\n"
            "Return strictly valid JSON mapping each target class name to:\n"
            '{"paired_class": str, "distinguishing_view": str, "confusion_analysis": str}'
        )
        step3a = self._call_json(sys_3a, user_3a)

        # Normalize Step 3A selections defensively
        confusion_plan = {}
        for idx, c in enumerate(tgt_classes):
            entry = step3a.get(c, {})
            paired = entry.get("paired_class", "")
            if paired not in tgt_classes or paired == c:
                paired = tgt_classes[(idx + 1) % len(tgt_classes)]
            dview = entry.get("distinguishing_view", "")
            if dview not in DIAGNOSTIC_VIEWS:
                dview = DIAGNOSTIC_VIEWS[idx % len(DIAGNOSTIC_VIEWS)]
            confusion_plan[c] = {
                "paired_class": paired,
                "distinguishing_view": dview,
                "confusion_analysis": entry.get("confusion_analysis", ""),
            }

        # Step 3B [R + I] + Step 3C [Intervention Consistency Check]
        sys_3b = (
            "You are a causal GPR physicist performing Intervention Effect Reasoning (R) and Controlled "
            "Single-View Substitution (I). Predict how substituting ONLY the selected distinguishing view "
            "with the paired confusable class's physical cue changes class separability and defines the "
            "physical failure boundary, while strictly keeping all 9 remaining views and new-area EM conditions fixed. "
            "No label leakage in the substituted view or intervened global text. Always output strictly valid JSON."
        )
        sys_3c = (
            "You are a causal intervention verification auditor (Module 3 - Intervention Consistency Check). "
            "Verify three strict criteria for each class intervention:\n"
            "1. single_view_isolation: ONLY the selected distinguishing view was substituted.\n"
            "2. remaining_view_preservation: all other 9 diagnostic views are preserved faithfully.\n"
            "3. electromagnetic_consistency: the substituted view and failure boundary reasoning obey the new area's "
            "calibrated GPR imaging mechanisms and have no label leakage.\n"
            "Always output strictly valid JSON."
        )

        # Batch R + I for all target classes in this transfer pair (compact, 3 or 5 classes)
        plan_context = {}
        for c in tgt_classes:
            paired = confusion_plan[c]["paired_class"]
            dview = confusion_plan[c]["distinguishing_view"]
            plan_context[c] = {
                "paired_class": paired,
                "distinguishing_view": dview,
                "confusion_analysis": confusion_plan[c]["confusion_analysis"],
                "original_class_view_text": tgt_views_by_class[c][dview],
                "paired_class_view_text": tgt_views_by_class[paired][dview],
                "original_global_text": tgt_views_by_class[c]["global"],
            }

        user_3b = (
            f"Transfer: {src_prof['display_name']} -> {tgt_prof['display_name']}\n"
            f"New-Area Calibrated Imaging Mechanisms:\n{json.dumps(m1_tgt['gpr_imaging_mechanisms'], indent=2)}\n\n"
            f"Per-Class Confusion Plan & Selected Distinguishing View:\n{json.dumps(plan_context, indent=2)}\n\n"
            "For EACH target class, perform:\n"
            "- intervention_effect_reasoning (R): 2-3 sentences predicting how substituting the selected distinguishing view "
            "from the paired class degrades separation and defines the physical failure boundary in the new area.\n"
            "- substituted_view_text (I): 2-3 sentences rewriting ONLY the selected distinguishing view by transplanting the "
            "paired class's physical B-scan cue under the new area's EM conditions (zero label leakage!).\n"
            "- intervened_global_text: 2-3 sentences updating the global physical profile to reflect ONLY this single-view "
            "substitution while preserving all other physical cues unchanged (zero label leakage!).\n\n"
            "Return strictly valid JSON mapping each target class name to:\n"
            '{"intervention_effect_reasoning": str, "substituted_view_text": str, "intervened_global_text": str}'
        )
        interventions_raw = self._call_json(sys_3b, user_3b)

        # Construct full 11-view intervened descriptions with exact remaining-view preservation + consistency check loop
        def assemble_full_views(raw_dict):
            assembled = {}
            for c in tgt_classes:
                dview = confusion_plan[c]["distinguishing_view"]
                paired = confusion_plan[c]["paired_class"]
                entry = raw_dict.get(c, {})
                # Exact preservation of all 9 non-selected diagnostic views!
                new_views = dict(tgt_views_by_class[c])
                sub_txt = entry.get("substituted_view_text", "").strip()
                if not sub_txt:
                    sub_txt = tgt_views_by_class[paired][dview]
                new_views[dview] = sub_txt
                iglob = entry.get("intervened_global_text", "").strip()
                if iglob:
                    new_views["global"] = iglob
                assembled[c] = {
                    "class_name": c,
                    "paired_class": paired,
                    "distinguishing_view": dview,
                    "confusion_analysis": confusion_plan[c]["confusion_analysis"],
                    "intervention_effect_reasoning": entry.get("intervention_effect_reasoning", ""),
                    "substituted_view_text": sub_txt,
                    "intervened_views": new_views,
                }
            return assembled

        assembled = assemble_full_views(interventions_raw)
        check_history = []

        for rev_idx in range(self.max_revisions + 1):
            # Programmatic verification of single-view isolation & remaining-view preservation + LLM EM check
            det_failed = {}
            for c in tgt_classes:
                dview = confusion_plan[c]["distinguishing_view"]
                preserved_ok = all(
                    assembled[c]["intervened_views"][v] == tgt_views_by_class[c][v]
                    for v in DIAGNOSTIC_VIEWS
                    if v != dview
                )
                leak = _strip_label_leakage(assembled[c]["substituted_view_text"], c, tgt_classes)
                if not preserved_ok:
                    det_failed[c] = "Non-selected views were modified."
                elif leak:
                    det_failed[c] = f"Label leakage in substituted_view_text ({leak})."

            check_payload = {
                c: {
                    "paired_class": assembled[c]["paired_class"],
                    "distinguishing_view": assembled[c]["distinguishing_view"],
                    "intervention_effect_reasoning": assembled[c]["intervention_effect_reasoning"],
                    "substituted_view_text": assembled[c]["substituted_view_text"],
                    "intervened_global_text": assembled[c]["intervened_views"]["global"],
                    "remaining_9_views_exact_match": True,
                }
                for c in tgt_classes
            }
            user_3c = (
                f"Transfer: {src_prof['display_name']} -> {tgt_prof['display_name']}\n"
                f"New-Area Calibrated Imaging Mechanisms:\n{json.dumps(m1_tgt['gpr_imaging_mechanisms'], indent=2)}\n\n"
                f"Candidate Interventions:\n{json.dumps(check_payload, indent=2)}\n\n"
                "Verify single_view_isolation, remaining_view_preservation, and electromagnetic_consistency "
                "(plus no label leakage) for each class.\n"
                "Return strictly valid JSON:\n"
                '{"overall_pass": true/false, "failed_classes": ["cls", ...], "issues": {"cls": "defect and fix"}}'
            )
            audit = self._call_json(sys_3c, user_3c)
            failed = list(audit.get("failed_classes", []))
            issues = dict(audit.get("issues", {}))
            for c, msg in det_failed.items():
                if c not in failed:
                    failed.append(c)
                issues[c] = f"{issues[c]} | {msg}" if c in issues else msg
            failed = [c for c in failed if c in tgt_classes]
            passed = (len(failed) == 0)
            check_history.append({"round": rev_idx, "overall_pass": passed, "failed_classes": failed, "issues": issues})

            if passed or rev_idx == self.max_revisions:
                break

            # Targeted revision for failed classes only
            rev_prompt = (
                f"Targeted Intervention Revision for {src_prof['display_name']} -> {tgt_prof['display_name']}.\n"
                f"New-Area Calibrated Imaging Mechanisms:\n{json.dumps(m1_tgt['gpr_imaging_mechanisms'], indent=2)}\n\n"
                f"Revise ONLY these classes: {failed}\n"
                f"Audit issues to fix:\n{json.dumps({c: issues.get(c, '') for c in failed}, indent=2)}\n"
                f"Context:\n{json.dumps({c: plan_context[c] for c in failed}, indent=2)}\n\n"
                "Return strictly valid JSON mapping each failed class name to:\n"
                '{"intervention_effect_reasoning": str, "substituted_view_text": str, "intervened_global_text": str}'
            )
            revised = self._call_json(sys_3b, rev_prompt)
            for c in failed:
                if c in revised:
                    interventions_raw[c] = revised[c]
            assembled = assemble_full_views(interventions_raw)

        result = {
            "source_dataset": source_dataset,
            "target_dataset": target_dataset,
            "model": self.model_name,
            "views": ["global"] + DIAGNOSTIC_VIEWS,
            "target_classes": tgt_classes,
            "verified_pass": check_history[-1]["overall_pass"],
            "verification_history": check_history,
            "interventions": [assembled[c] for c in tgt_classes],
        }
        save_json(str(out_path), result)
        print(
            f"[Module 3] Completed {source_dataset} -> {target_dataset} "
            f"(pass={result['verified_pass']})",
            flush=True,
        )
        return result

    # =========================================================================
    # Neural Text Embedding Extraction (SBERT + LLaMA with attention-mask pooling)
    # =========================================================================
    def encode_all_embeddings(
        self,
        datasets: List[str],
        transfer_pairs: List[Tuple[str, str]],
        backends: List[str] = ("sbert",),
    ) -> dict:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        views_order = ["global"] + DIAGNOSTIC_VIEWS
        manifest = {"llm": self.llm_tag, "model": self.model_name, "backends": {}}

        # Load Module 2 & Module 3 verified descriptions
        m2_bank = {
            ds: json.loads((self.base_out_dir / "module2" / f"{ds}.json").read_text(encoding="utf-8"))
            for ds in datasets
        }
        m3_bank = {}
        for src, tgt in transfer_pairs:
            p = self.base_out_dir / "module3" / f"{src}_to_{tgt}.json"
            if p.exists():
                m3_bank[(src, tgt)] = json.loads(p.read_text(encoding="utf-8"))

        for backend in backends:
            out_dir = self.rootpath / "embeddings" / backend
            mkdirp(str(out_dir))
            print(f"[Embed] Loading local {backend} encoder on {device}...", flush=True)

            if backend == "sbert":
                from sentence_transformers import SentenceTransformer

                local_sbert = "/data/model/sentence-transformers/all-mpnet-base-v2"
                sbert_source = os.environ.get(
                    "SBERT_MODEL_PATH",
                    local_sbert if os.path.isdir(local_sbert) else "sentence-transformers/all-mpnet-base-v2",
                )
                enc_model = SentenceTransformer(
                    sbert_source,
                    device=device,
                )

                def encode_batch(texts: List[str]) -> np.ndarray:
                    vecs = enc_model.encode(
                        texts,
                        batch_size=32,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                    )
                    return np.asarray(vecs, dtype=np.float32)

            elif backend == "llama":
                from transformers import AutoModel, AutoTokenizer, modeling_utils

                if not hasattr(modeling_utils, "ALL_PARALLEL_STYLES") or modeling_utils.ALL_PARALLEL_STYLES is None:
                    modeling_utils.ALL_PARALLEL_STYLES = ["tp", "none", "colwise", "rowwise"]
                model_path = os.environ.get("LLAMA_MODEL_PATH", "/data/model/meta-llama/Llama-3.1-8B-Instruct")
                tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                tokenizer.pad_token = tokenizer.eos_token
                enc_model = AutoModel.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                )
                if device == "cuda":
                    enc_model = enc_model.to("cuda:0")
                enc_model.eval()
                enc_device = next(enc_model.parameters()).device

                def encode_batch(texts: List[str]) -> np.ndarray:
                    all_vecs = []
                    bs = 8
                    for i in range(0, len(texts), bs):
                        chunk = texts[i : i + bs]
                        inputs = tokenizer(
                            chunk,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=256,
                        ).to(enc_device)
                        with torch.no_grad():
                            outputs = enc_model(
                                input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"],
                                use_cache=False,
                                output_hidden_states=False,
                                return_dict=True,
                            )
                            hidden = outputs.last_hidden_state.to(dtype=torch.float32)
                            mask = inputs["attention_mask"].unsqueeze(-1).to(dtype=torch.float32, device=hidden.device)
                            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                            pooled = torch.nn.functional.normalize(pooled, dim=-1)
                            all_vecs.append(pooled.cpu().numpy())
                    return np.concatenate(all_vecs, axis=0).astype(np.float32)

            else:
                raise ValueError(f"Unsupported backend: {backend}")

            backend_summary = {"class_embeddings": {}, "intervention_embeddings": {}}

            # 1. Encode Module 2 verified class descriptions -> (C, 11, D)
            for ds in datasets:
                m2 = m2_bank[ds]
                items = m2["class_descriptions"]
                flat_texts = []
                for item in items:
                    cls_name = item["class_name"]
                    prior = CLASS_PHYSICS_PRIORS.get(cls_name, "")
                    prefix = f"GPR target class: {cls_name}. {prior} " if prior else f"GPR target class: {cls_name}. "
                    for v in views_order:
                        flat_texts.append(prefix + item["verified_views"][v])
                arr = encode_batch(flat_texts).reshape(len(items), len(views_order), -1)
                save_path = out_dir / f"{ds}_{self.llm_tag}_{backend}.npy"
                np.save(str(save_path), arr)
                backend_summary["class_embeddings"][ds] = {
                    "path": str(save_path),
                    "shape": list(arr.shape),
                }
                print(f"[Embed/{backend}] Saved {save_path} shape={arr.shape}", flush=True)

            # 2. Encode Module 3 verified cross-area intervention descriptions -> (C_n, 11, D)
            for (src, tgt), m3 in m3_bank.items():
                items = m3["interventions"]
                flat_texts = []
                for item in items:
                    cls_name = item.get("class_name", item.get("target_class", ""))
                    prior = CLASS_PHYSICS_PRIORS.get(cls_name, "")
                    prefix = f"GPR target class: {cls_name}. {prior} " if prior else f"GPR target class: {cls_name}. "
                    for v in views_order:
                        flat_texts.append(prefix + item["intervened_views"][v])
                arr = encode_batch(flat_texts).reshape(len(items), len(views_order), -1)
                save_path = out_dir / f"{src}_to_{tgt}_{self.llm_tag}_{backend}_intervention.npy"
                np.save(str(save_path), arr)
                backend_summary["intervention_embeddings"][f"{src}->{tgt}"] = {
                    "path": str(save_path),
                    "shape": list(arr.shape),
                }
                print(f"[Embed/{backend}] Saved {save_path} shape={arr.shape}", flush=True)

            manifest["backends"][backend] = backend_summary

            # Release GPU VRAM cleanly between encoders
            del enc_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        save_json(str(self.base_out_dir / "manifest.json"), manifest)
        return manifest

    def run_all(
        self,
        datasets: Optional[List[str]] = None,
        backends: List[str] = ("sbert",),
        overwrite: bool = False,
        include_module3: bool = True,
    ) -> dict:
        datasets = datasets or list(DEFAULT_REAL_DATASETS)
        transfer_pairs = [
            (src, tgt) for src in datasets for tgt in datasets if src != tgt
        ]

        # Module 1: Physical Environment and Mechanism Reasoning (all areas in parallel)
        m1_results = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(datasets))) as pool:
            futs = {pool.submit(self.run_module1, ds, overwrite): ds for ds in datasets}
            for fut in as_completed(futs):
                ds = futs[fut]
                m1_results[ds] = fut.result()

        # Module 2: Physics-Guided Multi-View Description Generation + Two-Layer Self-Check
        m2_results = {}
        for ds in datasets:
            m2_results[ds] = self.run_module2(ds, m1_results[ds], overwrite=overwrite)

        # Module 3: Cross-Area Intervention Description Generation + Intervention Consistency Check
        if include_module3 and len(transfer_pairs) > 0:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = {
                    pool.submit(
                        self.run_module3,
                        src,
                        tgt,
                        m1_results[src],
                        m1_results[tgt],
                        m2_results[tgt],
                        overwrite,
                    ): (src, tgt)
                    for (src, tgt) in transfer_pairs
                }
                for fut in as_completed(futs):
                    fut.result()

        # Embedding Generation
        return self.encode_all_embeddings(datasets, transfer_pairs if include_module3 else [], backends=list(backends))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run 3-Module Physics-Informed Knowledge Generation & Embedding.")
    parser.add_argument("--rootpath", default=".", help="Project root directory")
    parser.add_argument("--model", default="gpt-6-luna", help="LLM model identifier")
    parser.add_argument("--llm_tag", default=None, help="Tag used in saved embedding filenames")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_REAL_DATASETS), choices=list(DATASET_PROFILES))
    parser.add_argument("--backends", nargs="+", default=["sbert"], choices=["sbert", "llama"])
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max_revisions", type=int, default=2)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_module3", action="store_true")
    cli_args = parser.parse_args()

    pipeline = PhysicsCoTPipeline(
        rootpath=cli_args.rootpath,
        model_name=cli_args.model,
        llm_tag=cli_args.llm_tag,
        temperature=cli_args.temperature,
        max_revisions=cli_args.max_revisions,
        max_workers=cli_args.max_workers,
    )
    pipeline.run_all(
        datasets=cli_args.datasets,
        backends=cli_args.backends,
        overwrite=cli_args.overwrite,
        include_module3=not cli_args.skip_module3,
    )
