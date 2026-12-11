"""Plugin-free, deterministic TensorRT-10 hybrid warp for Ditto.

Modified by AvatarRT to take an explicit engine directory and use FP32 sampling.

Ditto's `warp_network` graph contains two 5-D GridSample ops. TensorRT has no
native 5-D GridSample, and the custom `grid_sample_3d` plugin is built against
the TRT 8 ABI (won't even load on TRT 10) and is non-deterministic under
concurrent GPU load. Instead of the plugin we split the graph at the two
GridSample nodes into three plugin-free TRT 10 engines and run the two 5-D
bilinear grid samples in PyTorch fp32 between them (contention-immune):

    feature_3d,kp_s,kp_d --[segA TRT]--> gs1 vol,grid
    --[torch grid_sample 5D]--> gs1_out
    --[segB TRT]--> deform grid, occlusion
    --[torch grid_sample 5D on feature_3d]--> warped
    --[segC TRT]--> out (1,256,64,64)

Engines come from scripts/ditto/warp_split_segments.py + onnx2trt10-style build
(see the repo's PLAN / scratch harness). Technique from
https://github.com/RemiEtien/liveportrait-trt10-hybrid-warp (MIT).

Runtime design (matters — the naive TRTWrapper path was SLOWER than pytorch):
pre-allocated output buffers, inputs fed as torch CUDA tensors,
`execute_async_v3` on the CURRENT torch stream (ordered with the grid samples,
no cross-stream race), ONE synchronize per chain, and a process-wide lock (a TRT
execution context is not thread-safe and DittoReal may overlap idle-tick renders
with talk renders).

Caller contract matches upstream WarpNetwork: numpy in, numpy out.
"""
import logging
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

GS1_IN = "/dense_motion_network/GridSample_output_0"
A_OUT_VOL = "/dense_motion_network/Reshape_3_output_0"
A_OUT_GRID = "/dense_motion_network/Reshape_4_output_0"
B_OUT_DEFORM = "/dense_motion_network/Transpose_1_output_0"
B_OUT_OCC = "/dense_motion_network/Sigmoid_output_0"
GS2_OUT = "/GridSample_output_0"

def _torch_dtype(trt_dt):
    import tensorrt as trt
    return {trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16}.get(trt_dt, torch.float32)


class _Engine:
    """Plugin-free TRT engine with pre-allocated outputs; runs on the current
    torch stream; no per-call allocation, no per-call synchronize."""

    def __init__(self, path, logger, device="cuda"):
        import tensorrt as trt
        if not os.path.exists(path):
            raise FileNotFoundError(f"hybrid warp engine not found: {path}")
        with open(path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.in_dt = {}
        self.shape_of = {}
        self.outputs = []
        self.inputs = []
        out_specs = []
        for i in range(self.engine.num_io_tensors):
            nm = self.engine.get_tensor_name(i)
            shp = tuple(self.engine.get_tensor_shape(nm))
            dt = _torch_dtype(self.engine.get_tensor_dtype(nm))
            if self.engine.get_tensor_mode(nm) == trt.TensorIOMode.INPUT:
                self.in_dt[nm] = dt
                self.shape_of[nm] = shp
                self.inputs.append((nm, shp))
            else:
                out_specs.append((nm, shp, dt))
        for nm, shp, dt in out_specs:
            buf = torch.empty(shp, dtype=dt, device=device).contiguous()
            self.ctx.set_tensor_address(nm, buf.data_ptr())
            self.outputs.append((nm, buf))
        self._keep = []

    def run(self, feeds, keep_out=None):
        keep = keep_out if keep_out is not None else self._keep
        if keep_out is None:
            keep[:] = list(feeds.values())
        for nm, t in feeds.items():
            # TRT does NOT validate tensor sizes against the engine's static
            # shapes — a wrong-sized buffer is read as far as the engine
            # needs and silently yields garbage. Check here: a mismatched
            # lane (e.g. 64-edge features into a 32-edge engine) must fail
            # loudly, not render nonsense at a great frame rate.
            want = self.shape_of[nm]
            if tuple(t.shape) != want:
                raise ValueError(
                    f"engine input {nm} wants {want}, got {tuple(t.shape)}")
            t = t.to(self.in_dt[nm]).contiguous()
            keep.append(t)
            self.ctx.set_tensor_address(nm, t.data_ptr())
        stream = torch.cuda.current_stream()
        self.ctx.execute_async_v3(stream_handle=stream.cuda_stream)
        return dict(self.outputs)


#: fp16 grid samples (T15). The two 5-D grid samples between the hybrid's
#: engine segments run in fp32 today; fp16 kernels are ~2x faster on paper
#: but the win is contention-dependent, and the numerics cost is real
#: (gs1 vol spans the source pyramid, gs2 rereads f_3d). Opt-in until a
#: real-tensor gate passes on the box (see scripts/ditto/t15_fp16_gate.py):
#: mean|diff| <= 2e-4 against the fp32 sampler at the hybrid's own
#: acceptance scale, measured over real avatar tensors - NOT synthetic
#: randn (the INT8 gate proved a synthetic gate lies in both directions).
GRID_FP16 = False


class TRTWarpHybrid:
    _lock = threading.Lock()

    def __init__(self, engine_dir, device="cuda"):
        import tensorrt as trt
        self.device = device
        self.grid_fp16 = GRID_FP16
        trt_logger = trt.Logger(trt.Logger.ERROR)
        self.a = _Engine(os.path.join(engine_dir, "hyb_segA.engine"), trt_logger, device)
        self.b = _Engine(os.path.join(engine_dir, "hyb_segB.engine"), trt_logger, device)
        self.c = _Engine(os.path.join(engine_dir, "hyb_segC.engine"), trt_logger, device)
        self._resolve_io_names()
        # The batch dimension comes from the engines, so one code path serves
        # a B=1 set (per-frame calls) and a B=n set (one call per segment).
        self.batch = int(self.a.shape_of["feature_3d"][0])
        logger.info("[ditto] hybrid warp (TRT 10, plugin-free) from %s "
                    "(feature edge %d, batch %d, grid samples %s)",
                    engine_dir, self.feature_edge, self.batch,
                    "fp16" if self.grid_fp16 else "fp32")

    def _resolve_io_names(self):
        """Derive the cut-point tensor names from the engines themselves.

        The 512 lane was built from upstream's shipped ONNX (GridSample
        node names); engines exported from torch (the 256 lane) carry
        GridSample3D names. Keying by role rather than by literal string
        serves both — and any future re-export.
        """
        base = {"feature_3d", "kp_source", "kp_driving"}
        b_inputs = set(self.b.in_dt)
        cut = b_inputs - base
        assert len(cut) == 1, f"segB has unexpected inputs: {sorted(b_inputs)}"
        self.gs1_in = cut.pop()

        a_outs = [nm for nm, _ in self.a.outputs]
        assert len(a_outs) == 2, f"segA outputs: {a_outs}"
        # vol is the (bs*(1+kp), 4, D, H, W) source pyramid; grid ends in 3.
        vol_shp = self._shape_of(self.a.outputs, a_outs[0])
        self.a_out_vol, self.a_out_grid = (
            (a_outs[0], a_outs[1]) if vol_shp[-1] != 3
            else (a_outs[1], a_outs[0]))

        outs_b = {nm: shp for nm, shp in ((nm, buf.shape) for nm, buf in self.b.outputs)}
        occ = [nm for nm, shp in outs_b.items() if len(shp) == 4]
        deform = [nm for nm, shp in outs_b.items() if len(shp) == 5]
        assert len(occ) == 1 and len(deform) == 1, f"segB outputs: {outs_b}"
        self.b_out_occ = occ[0]
        self.b_out_deform = deform[0]

        c_inputs = [nm for nm in self.c.in_dt]
        assert self.b_out_occ in c_inputs and len(c_inputs) == 2, \
            f"segC inputs {c_inputs} do not carry segB's occlusion"
        self.gs2_out = next(nm for nm in c_inputs if nm != self.b_out_occ)

        gs2_shp = dict(self.c.inputs)[self.gs2_out]
        self.feature_edge = int(gs2_shp[-1])

    @staticmethod
    def _shape_of(pairs, name):
        for nm, buf in pairs:
            if nm == name:
                return tuple(buf.shape)
        raise KeyError(name)

    @staticmethod
    def _grid_sample(vol, grid):
        return F.grid_sample(vol.float(), grid.float(), mode="bilinear",
                             padding_mode="zeros", align_corners=False)

    def _grid_sample_lane(self, vol, grid):
        """T15: fp16 sampler behind the env, output upcast for the fp32
        engine segments. fp32 is the default lane until the box gate passes.
        """
        if not self.grid_fp16:
            return self._grid_sample(vol, grid)
        out = F.grid_sample(vol.half(), grid.half(), mode="bilinear",
                            padding_mode="zeros", align_corners=False)
        if out.dtype != torch.float32:
            out = out.float()
        return out

    # ── batched lane (engines built with a batch dimension > 1) ───────────
    # The shipped hybrid engines are B=1, so the live loop runs one chain per
    # engine call: 25-26 ms a frame for three calls and two grid samples.
    #
    # Measured 2026-11-30, five frames through the hybrid segments built at
    # batch 10 (`warp_b10_engines`, numerically identical — max|diff| 6.3e-3,
    # mean 2.0e-4 on outputs spanning -0.37..0.51): the batched lane costs
    # **163 ms against 92 ms** for the per-frame lane. Batching the warp is a
    # LOSS, because its cost is per-frame compute, not launch overhead — the
    # opposite of what the stage table looked like. Kept because the guard is
    # the engines' own batch dimension (inert for a B=1 set) and because the
    # next reader should find this number before writing the same code.
    #
    # Pinched by `scripts/ditto/warp_batch_gate.py`: equality per frame and
    # the timing of both lanes, over a batch of the hold's size.
    #
    # The two 5-D grid samples stay per-frame in either lane: their batch axis
    # is the source pyramid (B*(1+kp)), not the frame, so they cannot be
    # stacked into one call.
    #
    # Padding: a short window repeats its last frame, and the pads are dropped
    # from the result — the same contract as the batched decoder, and it is
    # only safe because every block of this graph normalises per sample.

    def _pad_batch(self, t):
        B = self.batch
        if t.shape[0] >= B:
            return t
        fill = t[-1:].repeat(B - t.shape[0], *([1] * (t.dim() - 1)))
        return torch.cat([t, fill])

    def _engines_batched(self, f3d, kps, kpd, n, keep):
        """segA/B/C once each over `n` frames; returns the batch's (B,...) out."""
        base = {"feature_3d": self._pad_batch(f3d),
                "kp_source": self._pad_batch(kps),
                "kp_driving": self._pad_batch(kpd)}
        keep.extend(base.values())
        a_out = self.a.run(base, keep)
        vol, grid = a_out[self.a_out_vol], a_out[self.a_out_grid]
        per = vol.shape[0] // self.batch
        if per * self.batch != vol.shape[0]:
            raise RuntimeError(
                f"segA volume {tuple(vol.shape)} is not {self.batch} x per-frame rows")
        gs1 = torch.cat([self._grid_sample_lane(vol[i * per:(i + 1) * per],
                                                grid[i * per:(i + 1) * per])
                         for i in range(n)])
        if gs1.shape[0] < self.batch * per:
            # Pad by whole frames, not by rows: a padded frame must be a copy
            # of a real one, or the pads hold a pyramid that no frame made.
            miss = self.batch - n
            gs1 = torch.cat([gs1, gs1[-per:].repeat(miss, 1, 1, 1, 1)])
        keep.append(gs1)
        b_feeds = dict(base)
        b_feeds[self.gs1_in] = gs1
        keep.append(gs1)
        b_out = self.b.run(b_feeds, keep)
        deform = b_out[self.b_out_deform]
        occ = b_out[self.b_out_occ]
        warped = torch.cat([self._grid_sample_lane(f3d[i:i + 1], deform[i:i + 1])
                            for i in range(n)])
        keep.append(warped)
        c_feeds = {self.gs2_out: self._pad_batch(warped),
                   self.b_out_occ: self._pad_batch(occ[:n])}
        keep.extend(c_feeds.values())
        return self.c.run(c_feeds, keep)["out"]

    def __call__(self, feature_3d, kp_source, kp_driving):
        f3d = torch.from_numpy(np.ascontiguousarray(feature_3d)).to(self.device)
        kps = torch.from_numpy(np.ascontiguousarray(kp_source)).to(self.device)
        kpd = torch.from_numpy(np.ascontiguousarray(kp_driving)).to(self.device)

        with TRTWarpHybrid._lock:
            if self.batch > 1:
                keep = []
                out = self._engines_batched(f3d, kps, kpd, 1, keep)
                torch.cuda.current_stream().synchronize()
                del keep[:]
                return out[0].clone().cpu().numpy()
            base = {"feature_3d": f3d, "kp_source": kps, "kp_driving": kpd}
            a_out = self.a.run(base)
            gs1 = self._grid_sample_lane(a_out[self.a_out_vol], a_out[self.a_out_grid])
            b_feeds = dict(base)
            b_feeds[self.gs1_in] = gs1
            b_out = self.b.run(b_feeds)
            occ = b_out[self.b_out_occ].clone()
            warped = self._grid_sample_lane(f3d, b_out[self.b_out_deform])
            c_out = self.c.run({self.gs2_out: warped, self.b_out_occ: occ})
            torch.cuda.current_stream().synchronize()
            return c_out["out"].clone().cpu().numpy()

    # ── device-resident batch lane ────────────────────────────────────────
    # The live GPU half runs the 10-frame window as 10 independent warp
    # chains. The sync/D2H above is per-chain — 10 pipeline drains per batch,
    # and decode then copies the result back to the device. The batch lane
    # removes exactly that: all 10 chains enqueue back-to-back on the SAME
    # stream (kernel order alone makes the shared engine output buffers
    # safe), ONE sync before decode, zero host round-trips.
    #
    # Numerics: identical kernels, identical order, identical inputs — the
    # only difference is WHEN the host waits. Buffer-reuse hazard: each
    # chain's inputs are kept alive and its outputs CONSUMED (grid-sampled
    # into fresh tensors) before the next chain overwrites the engine's
    # static output buffers, so a chain never reads a later chain's data.
    #
    # f_s staging: feature_3d is 8.4 MB fp32 per frame; the live loop cycles
    # a small frame pool (~75), so per-batch H2D of ~84 MB (pageable, ~2
    # ms + cache pollution) is pure waste. prime_f_s() stages the whole
    # pool once as fp32 device tensors; run_batch_dev then touches host
    # memory only for the 21x3 keypoint arrays (252 B). dtype is fp32
    # because ALL hybrid engines are fp32-I/O (a fp16 store would add a
    # cast kernel per frame — the pool is ~630 MB at edge 64, affordable).

    _F_S_KEEPALIVE = {}  # class-level: staged pools outlive their avatar obj

    def prime_f_s(self, frames_fp32, key=None):
        """Stage the cyclic f_s pool on device for ONE avatar.

        frames_fp32: list of (32, E, E, D) fp32 numpy arrays in frame-index
        order (the avatar's f_s_list, AFTER edge shrink).

        The pool IS the avatar's appearance -- run_batch_dev() takes f_s from
        it by frame index and never from its caller -- so it has to be
        re-staged whenever the session's avatar changes. The pool hangs off
        the engine, and the engine is cached for the whole process, so
        "already staged, keep it" served every later session the FIRST
        avatar's face. `key` names the artifact the frames came from: the same
        key is a no-op, a different key re-stages.
        """
        staged = getattr(self, "_f_s_pool", None) is not None
        same_key = key is not None and key == getattr(self, "_f_s_pool_key", None)
        if staged and (same_key or key is None):
            return
        pool = [torch.as_tensor(np.ascontiguousarray(arr[None]),
                                dtype=torch.float32, device=self.device)
                for arr in frames_fp32]
        old = getattr(self, "_f_s_pool", None)
        self._f_s_pool = pool
        self._f_s_pool_key = key
        TRTWarpHybrid._F_S_KEEPALIVE[id(self)] = pool
        del old
        logger.info("[ditto] f_s pool staged: %d frames, %.0f MB, edge %d%s",
                    len(pool), sum(t.numel() for t in pool) * 4 / 1e6,
                    self.feature_edge,
                    f" (avatar {key[0]})" if key else "")

    def run_batch_dev(self, chains, device_out=True):
        """Device-native batch lane. chains: iterable of (frame_idx, x_s,
        x_d); f_s comes from the staged pool (no per-batch H2D of the 8.4 MB
        volumes). x_s/x_d are numpy (they come from the CPU half).

        Enqueues every chain on the current stream; returned tensors are
        fresh copies, never the engine's static output buffers. Decode
        consumes on-stream, its sync is the window's one wait."""
        pool = getattr(self, "_f_s_pool", None)
        if pool is None:
            raise RuntimeError("run_batch_dev called before prime_f_s()")
        outs = []
        keep = []
        with TRTWarpHybrid._lock:
            if self.batch > 1 and chains:
                chains = list(chains)
                n = len(chains)
                f3d = torch.stack([pool[i] for i, _, _ in chains]).squeeze(1)
                # Keypoints arrive as (1, 21, 3) per chain; the batched engines
                # want (n, 21, 3) — same trailing shape, one row per frame.
                tail = tuple(self.a.shape_of["kp_source"][1:])
                kps = torch.stack([torch.from_numpy(np.ascontiguousarray(c[1]))
                                   .reshape(tail) for c in chains]).to(self.device)
                kpd = torch.stack([torch.from_numpy(np.ascontiguousarray(c[2]))
                                   .reshape(tail) for c in chains]).to(self.device)
                keep.extend([f3d, kps, kpd])
                out_b = self._engines_batched(f3d, kps, kpd, n, keep)
                outs = [out_b[i].float() if out_b.dtype != torch.float32
                        else out_b[i].clone() for i in range(n)]
                del keep[:]
            else:
                for frame_idx, x_s, x_d in chains:
                    f3d = pool[frame_idx]
                    kps = torch.from_numpy(
                        np.ascontiguousarray(x_s)).to(self.device)
                    kpd = torch.from_numpy(
                        np.ascontiguousarray(x_d)).to(self.device)
                    base = {"feature_3d": f3d, "kp_source": kps,
                            "kp_driving": kpd}
                    a_out = self.a.run(base, keep)
                    gs1 = self._grid_sample_lane(
                        a_out[self.a_out_vol], a_out[self.a_out_grid])
                    b_feeds = dict(base)
                    b_feeds[self.gs1_in] = gs1
                    b_out = self.b.run(b_feeds, keep)
                    occ = b_out[self.b_out_occ]
                    warped = self._grid_sample_lane(f3d, b_out[self.b_out_deform])
                    c_out = self.c.run({self.gs2_out: warped,
                                        self.b_out_occ: occ}, keep)
                    out = c_out["out"]
                    outs.append(out.float() if out.dtype != torch.float32
                                else out.clone())
                    # All consumers run on this torch stream. Once the
                    # output is cloned, later chains can reuse its scratch.
                    keep.clear()
        if device_out:
            return outs
        torch.cuda.current_stream().synchronize()
        return [t.cpu().numpy() for t in outs]
