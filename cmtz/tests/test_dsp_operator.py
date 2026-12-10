"""Run with pytest; no optional dependencies for Python path."""
import random
import shutil
import subprocess
from pathlib import Path
import pytest
from cmtz import compile_program

SOURCE = (Path(__file__).resolve().parents[2]/"examples"/"fm_operator.cmtz").read_text()

def table():
    # Synthetic signed deltas/values exercise the packed ROM and interpolation,
    # independent of the MSFA table generator.
    return [(((-10000+i*19)&0x3ffff)<<26)|((i*17001-8000000)&0x3ffffff)
            for i in range(1024)]

def signed(x,w):
    return ((x+(1<<(w-1)))&((1<<w)-1))-(1<<(w-1))

def oracle(p,m,g,t):
    a=(p+m)&0xffffff
    entry=t[a>>14]
    base=signed(entry,26)
    delta=signed(entry>>26,18)
    sine=signed(base+((delta*(a&16383))>>14),26)
    return signed((sine*signed(g,28))>>24,32)

def compile_graph():
    r=compile_program(SOURCE,backend_options={"roms":{"sine_delta":table()}})
    assert r.ok,r.errors
    assert r.ir_program.latency==5
    return r.ir_program

def vectors():
    rng=random.Random(47)
    yield (0,0,0)
    yield (0xffffff,1,-(1<<27))
    yield (0x3fff,0, (1<<27)-1)
    for _ in range(4096):
        yield (rng.randrange(1<<24),rng.randrange(1<<24),rng.randrange(-(1<<27),1<<27))

def test_python():
    graph=compile_graph()
    t=table()
    for p,m,g in vectors():
        assert graph.evaluate(dict(phase=p,modulation=m,gain=g))["sample_out"]==oracle(p,m,g,t)

def test_missing_rom():
    assert not compile_program(SOURCE).ok

def test_rtl(tmp_path):
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("Icarus unavailable")
    graph=compile_graph()
    t=table()
    v=list(vectors())[:512]
    # Drive consecutive transactions and bubbles, check after NBA.
    seq=[]
    for i,x in enumerate(v):
        if i%7==0: seq.append(None)
        seq.append(x)
    seq.extend([None]*graph.latency)
    L=["module tb; reg clk=0; always #5 clk=~clk;",
       "reg valid=0; reg [23:0] p=0,m=0; reg signed [27:0] g=0;",
       "wire ov; wire signed [31:0] y;",
       "cmtz_dsp dut(.clk(clk),.in_valid(valid),.in_phase(p),.in_modulation(m),.in_gain(g),.out_valid(ov),.out_sample_out(y));",
       "initial begin"]
    for i,x in enumerate(seq):
        L.append("@(negedge clk);")
        if x is None: L.append("valid=0;")
        else:
            p,m,g=x
            L.append(f"valid=1;p=24'h{p:x};m=24'h{m:x};g=28'h{g&0xfffffff:x};")
        L.append("@(posedge clk); #1;")
        j=i-graph.latency+1
        e=seq[j] if j>=0 else None
        if e is None: L.append("if(ov!==0) $fatal(1,\"unexpected valid\");")
        else:
            y=oracle(*e,t)&0xffffffff
            L.append(f"if(ov!==1 || y!==32'h{y:08x}) $fatal(1,\"sample {j}\");")
    L += ["$display(\"PASS\"); $finish; end endmodule"]
    (tmp_path/"dut.v").write_text(graph.emit_verilog())
    (tmp_path/"tb.v").write_text("\n".join(L))
    subprocess.run(["iverilog","-g2012","-s","tb","-o","sim","dut.v","tb.v"],cwd=tmp_path,check=True)
    subprocess.run(["vvp","sim"],cwd=tmp_path,check=True)
