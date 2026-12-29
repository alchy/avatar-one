"""`avatar_one.sdk.nn` – FitNet, diferencovatelná FK, DQS mesh, IK doladění, ztrátové funkce a trénink."""

from avatar_one.sdk.body.kin import Kin, rot6d_to_R, rotvec_to_R
from avatar_one.sdk.body.mesh import (
    BodyShapeFit, Mesh, SECTIONS, dqs, fit_body_shape_to_silhouette, prepare_silhouette, rim_weight,
    silhouette_frame_loss,
)
from avatar_one.sdk.nn.head_helper import (
    CANON_IOD_M, HEAD_TO_NECK_OFFSET_M, HeadHelperNet, estimate_head_scale_from_iod, head_helper_loss,
)
from avatar_one.sdk.nn.infer import find_default_checkpoint, infer_on_arrays, load_body_shape, predict_clip
from avatar_one.sdk.nn.losses import gauss_nll, huber, pose_kp, synth_loss, teacher_loss
from avatar_one.sdk.perception.masks import (
    MASK_CACHE_VER, ForegroundMasks, compute_mask_iou, extract_foreground_masks, extract_mask_spline,
    filter_disconnected_by_pose, find_mask_cache, find_u2net_onnx, mask_cache_is_fresh, mask_cache_version,
    segment_person_onnx, segment_person_opencv,
)
from avatar_one.sdk.nn.model import (
    BODY, BONES, CONTACT_MODEL, CONTACT_TO_CANONICAL, DEFAULT, K_HYP, N_DOF, N_KP, VITERBI_WR,
    build_model, fuse_shape, load_checkpoint, unpack, viterbi,
)
from avatar_one.sdk.nn.motion_gen import (
    MotionControlNet, extract_controls_from_clip, find_default_motion_gen_checkpoint,
    generate_controlled_clip, load_motion_control_net, train_motion_control_net,
)
from avatar_one.sdk.nn.refine import clean_detections, refine_segment, solve_root_ls
from avatar_one.sdk.nn.train import discover_corpus_clips, prepare_clip_inputs, train_on_clips, train_step_teacher

__all__ = [
    "BODY", "BONES", "CONTACT_MODEL", "CONTACT_TO_CANONICAL", "DEFAULT", "K_HYP", "N_DOF", "N_KP", "SECTIONS",
    "VITERBI_WR", "Kin", "Mesh", "build_model", "clean_detections", "dqs", "fuse_shape", "gauss_nll", "huber",
    "load_checkpoint", "pose_kp", "predict_clip", "prepare_clip_inputs", "refine_segment", "rot6d_to_R",
    "rotvec_to_R", "solve_root_ls", "synth_loss", "teacher_loss", "train_on_clips", "train_step_teacher",
    "unpack", "viterbi",
]
