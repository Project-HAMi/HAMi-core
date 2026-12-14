import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hack"))
from check_cuda_hook_consistency import extract_wrapper_definitions

with TemporaryDirectory() as tmp:
    source = Path(tmp) / "wrapper.c"
    source.write_text("""CUresult cuInit(unsigned int flags);
/*
CUresult cuOld(void) { return CUDA_SUCCESS; }
*/
CUresult CUDAAPI cuExample(
    int arg) { return CUDA_SUCCESS; }
""")
    assert extract_wrapper_definitions([source]) == {"cuExample"}
