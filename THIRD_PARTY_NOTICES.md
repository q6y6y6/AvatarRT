# Third-party inference code

The files listed below are distributed under their respective licenses in
[licenses/](licenses/). Model checkpoints and videos are obtained separately.
See the model providers' terms before using or redistributing those files.
The original Wav2Lip distribution specifies personal, research and
non-commercial use.

| AvatarRT files | Source and changes |
| --- | --- |
| `avatarrt/adapters/avatar/wav2lip/model.py` | Wav2Lip256 network from [the pinned LiveTalking release](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da/avatars/wav2lip). Kept the single-batch inference network and its checkpoint names. [Apache-2.0](licenses/LiveTalking-Apache-2.0.txt) |
| `avatarrt/adapters/avatar/sfd/` | S3FD model and box operations from [face-alignment](https://github.com/1adrianb/face-alignment) via [the pinned integration](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da/avatars/wav2lip/face_detection). Kept CPU batch detection and its original channel order. [BSD-3-Clause](licenses/face-alignment-BSD-3-Clause.txt), [Apache-2.0 integration](licenses/LiveTalking-Apache-2.0.txt) |
| `avatarrt/adapters/avatar/musetalk/models.py` | Minimal model loading and preprocessing based on [MuseTalk](https://github.com/TMElyralab/MuseTalk) and [the pinned integration](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da/avatars/musetalk). Loads the Whisper encoder through Transformers. [MIT](licenses/MuseTalk-MIT.txt), [NOTICE](licenses/MuseTalk-NOTICE.txt), [Apache-2.0 integration](licenses/LiveTalking-Apache-2.0.txt) |
| `avatarrt/adapters/avatar/ditto/_vendor/core/` | [Ditto](https://github.com/antgroup/ditto-talkinghead/tree/c3e47eee2e626500017a0556b470d6d4182f85e8) inference modules. The [pinned adapter patch set](https://github.com/anthony-rm/livetalking/tree/856e0c1059e21f381cc788d361c81b9f9970aa5b/avatars/ditto/patches) forwards device selection and provides TensorRT 10 compatibility. AvatarRT reports empty portrait sources and imports current CUDA bindings when necessary. [Apache-2.0](licenses/Ditto-Apache-2.0.txt) |
| `avatarrt/adapters/avatar/ditto/paste.py` | Mask caching and OpenCV region blending adapted from the [Ditto renderer](https://github.com/anthony-rm/livetalking/blob/856e0c1059e21f381cc788d361c81b9f9970aa5b/avatars/ditto/renderer.py). AvatarRT keeps a full-resolution mask and the source sampling grid. [Apache-2.0](licenses/Ditto-integration-Apache-2.0.txt) |
| `avatarrt/adapters/avatar/ditto/_vendor/trt_*.py` and `build_engines.py` | Hybrid warp and decoder interfaces from [the pinned Ditto integration](https://github.com/anthony-rm/livetalking/tree/856e0c1059e21f381cc788d361c81b9f9970aa5b/avatars/ditto), with explicit engine paths. The plugin-free warp technique credits [liveportrait-trt10-hybrid-warp](https://github.com/RemiEtien/liveportrait-trt10-hybrid-warp). [Apache-2.0](licenses/Ditto-integration-Apache-2.0.txt), [MIT](licenses/hybrid-warp-MIT.txt) |

Ditto's bundled inference code includes work from [LivePortrait](https://github.com/KwaiVGI/LivePortrait),
[S2G-MDDiffusion](https://github.com/thuhcsi/S2G-MDDiffusion),
[ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2), [timm](https://github.com/huggingface/pytorch-image-models)
and [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch).
See the [LivePortrait](licenses/LivePortrait-MIT.txt), [S2G-MDDiffusion](licenses/S2G-MDDiffusion-MIT.txt),
[ConvNeXt V2](licenses/ConvNeXt-V2-LICENSE.txt),
[timm](licenses/timm-Apache-2.0.txt) and [rotary-embedding-torch](licenses/rotary-embedding-torch-MIT.txt) notices.
