"""`avatar_one.sdk.nn` – neurální návrh pózy (FitNet), diferencovatelná FK, IK doladění a inferenční API."""

from avatar_one.sdk.nn.infer import predict_clip
from avatar_one.sdk.nn.kin import Kin, rot6d_to_R, rotvec_to_R
from avatar_one.sdk.nn.model import (
    BODY, BONES, CONTACT_MODEL, CONTACT_TO_CANONICAL, DEFAULT, K_HYP, N_DOF, N_KP, VITERBI_WR,
    build_model, fuse_shape, load_checkpoint, unpack, viterbi,
)
from avatar_one.sdk.nn.refine import clean_detections, refine_segment, solve_root_ls

__all__ = [
    "BODY", "BONES", "CONTACT_MODEL", "CONTACT_TO_CANONICAL", "DEFAULT", "K_HYP", "N_DOF", "N_KP", "VITERBI_WR",
    "Kin", "build_model", "clean_detections", "fuse_shape", "load_checkpoint", "predict_clip",
    "refine_segment", "rot6d_to_R", "rotvec_to_R", "solve_root_ls", "unpack", "viterbi",
]
