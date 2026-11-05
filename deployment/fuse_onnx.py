"""Graft pre-processing and EfficientNMS onto an exported YOLO ONNX model (fused low-overhead pipeline).

Input stage : uint8 HWC (B, raw, raw, 3) BGR -> float -> NCHW -> RGB -> bilinear resize (half-pixel) to the network size -> /255.
Output stage: (B, 4+nc, N) -> boxes/scores -> EfficientNMS_TRT (class-wise, score >= 0.05, IoU 0.7, 300 boxes).

Usage: python fuse_onnx.py base.onnx fused.onnx --raw 2048        # raw = side of the uint8 input (full image, window or tile)
       python fuse_onnx.py base.onnx preonly.onnx --raw 1024 --no-nms
Raw sizes used in the paper: full-frame models 2048; c2f refiner (1024-px windows) 1024; SAHI-A tiles 1024; SAHI-B tiles 1280.
"""
import argparse, numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

def graft(src, dst, raw, with_nms=True, thr=0.05, iou=0.7, max_out=300):
    m = onnx.load(src); g = m.graph
    inp = g.input[0]; B, C, S, _ = [d.dim_value for d in inp.type.tensor_type.shape.dim]; old = inp.name
    g.input.remove(inp); g.input.insert(0, helper.make_tensor_value_info("raw", TensorProto.UINT8, [B, raw, raw, 3]))
    g.initializer.extend([numpy_helper.from_array(np.array([2, 1, 0], np.int64), "pp_idx"), numpy_helper.from_array(np.array([B, 3, S, S], np.int64), "pp_sizes"),
                          numpy_helper.from_array(np.array([1 / 255.0], np.float32), "pp_scale")])
    pre = [helper.make_node("Cast", ["raw"], ["pp_f"], to=TensorProto.FLOAT),
           helper.make_node("Transpose", ["pp_f"], ["pp_t"], perm=[0, 3, 1, 2]),
           helper.make_node("Gather", ["pp_t", "pp_idx"], ["pp_rgb"], axis=1),
           helper.make_node("Resize", ["pp_rgb", "", "", "pp_sizes"], ["pp_rs"], mode="linear", coordinate_transformation_mode="half_pixel"),
           helper.make_node("Mul", ["pp_rs", "pp_scale"], [old])]
    for n in reversed(pre): g.node.insert(0, n)
    if with_nms:
        out = g.output[0]; on = out.name; N = out.type.tensor_type.shape.dim[2].dim_value; nc = out.type.tensor_type.shape.dim[1].dim_value - 4
        g.output.remove(out)
        g.initializer.extend([numpy_helper.from_array(np.array([0, 0, 0], np.int64), "s0"), numpy_helper.from_array(np.array([B, N, 4], np.int64), "s1"),
                              numpy_helper.from_array(np.array([0, 0, 4], np.int64), "s2"), numpy_helper.from_array(np.array([B, N, 4 + nc], np.int64), "s3")])
        g.node.extend([helper.make_node("Transpose", [on], ["o_t"], perm=[0, 2, 1]),
                       helper.make_node("Slice", ["o_t", "s0", "s1"], ["boxes"]), helper.make_node("Slice", ["o_t", "s2", "s3"], ["scores"]),
                       helper.make_node("EfficientNMS_TRT", ["boxes", "scores"], ["num_dets", "det_boxes", "det_scores", "det_classes"],
                                        background_class=-1, box_coding=1, iou_threshold=iou, max_output_boxes=max_out, plugin_version="1", score_activation=0, score_threshold=thr)])
        g.output.extend([helper.make_tensor_value_info("num_dets", TensorProto.INT32, [B, 1]), helper.make_tensor_value_info("det_boxes", TensorProto.FLOAT, [B, max_out, 4]),
                         helper.make_tensor_value_info("det_scores", TensorProto.FLOAT, [B, max_out]), helper.make_tensor_value_info("det_classes", TensorProto.INT32, [B, max_out])])
    onnx.save(m, dst)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--raw", type=int, required=True); ap.add_argument("--no-nms", action="store_true")
    a = ap.parse_args(); graft(a.src, a.dst, a.raw, not a.no_nms); print("wrote", a.dst)
