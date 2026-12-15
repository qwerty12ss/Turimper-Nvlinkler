"""OmniRoute adapter for the mixed SM75 TP2 H10 engine."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from launch import launch, ROOT

os.umask(0o077)
data = Path.home() / ".local/share"
engine = data / "weicj-post4-trio-20261210/engine"
site = engine / "site"
cuda = Path("/usr/local/cuda-13.0")
venv = Path("/opt/vllm-2080ti/venv")
driver = engine / "driver" / Path("/sys/module/nvidia/version").read_text().strip()
cache = engine / "cache"
state = Path("/run/local-model-router/qwen4-fp8")
state.mkdir(mode=0o700, exist_ok=True)
# Set affinity according to local NUMA topology.
if not os.environ.get("Q4_TP_CORES"):
    raise RuntimeError("Set Q4_TP_CORES to two CPU lists separated by /")
os.environ["PYTHONPATH"] = f"{engine}/dsl:{site}"
args = SimpleNamespace(arm="B", context=512,
    target=data / "ai-models/Qwen4-35B-A3B-FP8",
    draft=data / "ai-models/Qwen4-35B-A3B-Dflash2")
packs=data/'ai-models/qwen4-sm75-w2d-packs'
if (packs/'packs.json').read_bytes() != (ROOT/'packs.json').read_bytes():
    raise RuntimeError('Unexpected mixed packs manifest')
os.environ["MIXED75_PACKS"]=str(packs)
print('Qwen4 TP2 H10 APC=on GDN HC75 W13/W2 8x128 separate SiLU DFlash2 K7 30% NVFP4',flush=True)
cmd, env = launch(args, state, 18080, os.environ["VLLM_API_KEY"])
env.update(
    CUDA_HOME=str(cuda), PATH=f"{cuda}/bin:{venv}/bin:"+os.environ["PATH"],
    LD_LIBRARY_PATH=":".join(map(str,[driver, site/"torch/lib", site/"nvidia/cu13/lib",
        site/"nvidia/cudnn/lib", site/"nvidia/nccl/lib",
        venv/"lib/python3.12/site-packages/nvidia/cu13/lib", cuda/"lib64"])),
    HF_MODULES_CACHE=str(engine/"hf-modules"), XDG_CACHE_HOME=str(cache),
    VLLM_CACHE_ROOT=str(cache/"vllm"), FLASHINFER_WORKSPACE_BASE=str(cache/"flashinfer"),
    TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"), TRITON_CACHE_DIR=str(cache/"triton"),
    PYTHONDONTWRITEBYTECODE="1")
config = json.loads((state/"env.json").read_text())
# The benchmark reserves another 22,528 positions after a full 512K test input.
# Use that headroom for variable shapes and multimodal workspaces in serving.
config.update(HYBRID_CLOCK="0", HYBRID_PRECOUNTS="0", HYBRID_CHECK_CACHE="0", KV_BYTES="3770000000")
env.update(config)
(state/"env.json").write_text(json.dumps(config, indent=2))
for flag, value in {
    "--served-model-name": "qwen4-35b-a3b-fp8",
    "--max-model-len": "524288", "--kv-cache-memory-bytes": config["KV_BYTES"],
    "--limit-mm-per-prompt": '{"image":524288,"video":0,"audio":0}',
}.items():
    cmd[cmd.index(flag)+1] = value
cmd += ["--enable-auto-tool-choice","--tool-call-parser","qwen4","--enable-force-include-usage",
        "--reasoning-effort-map",'{"minimal":"low","medium":"high","max":"xhigh"}']
if "--enable-prefix-caching" not in cmd or "--no-enable-prefix-caching" in cmd or not (ROOT/"stable.so").is_file():
    raise RuntimeError("H10 APC preflight failed")
for artifact in ("d3_adapter.py", "draft_fit.bin", "d3_k7.so", "p7.py", "libp7.so", "pre9.so", "pipeline9.so", "refresh9.so", "offsets.so", "shard.so",
                 "ready.so", "tree7.so", "head7.so", "online.so", "map0.bin", "map1.bin",
                 "route75.so", ".build/site/vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so"):
    if not (ROOT / artifact).is_file():
        raise RuntimeError(f"Missing H10 artifact {artifact}")
os.chdir(ROOT/"rev2")
os.execvpe("numactl", ["numactl",'--cpunodebind='+os.environ['Q4_NODE'],'--preferred='+os.environ['Q4_NODE'],*cmd], env)
