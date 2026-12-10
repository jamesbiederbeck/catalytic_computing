"""Experimental typed bit-vector DAG for CMTZ DSP programs.

Opt-in dsp(); dialect. Not a finite field or a catalytic cost proof.
ROMs are immutable compile-time bindings, one synchronous read per node.
Every arithmetic node is registered; slices are wires. No backpressure.
"""
from dataclasses import dataclass
from .lexer import tokenize
from .parser import Parser

@dataclass(frozen=True)
class Bits:
    width: int
    signed: bool = False
    def __post_init__(self):
        if not 1 <= self.width <= 128:
            raise ValueError("width must be 1..128")
    def raw(self, x):
        return x & ((1 << self.width)-1)
    def value(self, x):
        x = self.raw(x)
        return x-(1<<self.width) if self.signed and x>>(self.width-1) else x

@dataclass
class Node:
    name: str
    op: str
    args: tuple
    typ: Bits
    depth: int
    params: tuple = ()

@dataclass
class DSPProgram:
    nodes: dict
    outputs: dict
    roms: dict

    @property
    def inputs(self):
        return {n.name:n.typ for n in self.nodes.values() if n.op=="input"}

    @property
    def latency(self):
        return max(1, *(self.nodes[n].depth for n in self.outputs.values()))

    def evaluate(self, inputs):
        if set(inputs)!=set(self.inputs):
            raise ValueError("input names do not match")
        vals={}
        for n in self.nodes.values():
            a=[vals[x] for x in n.args]
            if n.op=="input": v=inputs[n.name]
            elif n.op=="wrap_add": v=a[0]+a[1]
            elif n.op=="slice_bits":
                v=self.nodes[n.args[0]].typ.raw(a[0]) >> n.params[0]
            elif n.op=="rom_read": v=self.roms[n.params[0]][a[0]]
            elif n.op=="mul_shift": v=(a[0]*a[1])>>n.params[0]
            else: raise ValueError(n.op)
            vals[n.name]=n.typ.value(v)
        return {k:vals[v] for k,v in self.outputs.items()}

    def emit_verilog(self, module_name="cmtz_dsp"):
        import re
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",module_name):
            raise ValueError("invalid module name")
        def decl(t):
            return ("signed " if t.signed else "")+f"[{t.width-1}:0]"
        ports=["input clk","input in_valid"]
        ports += [f"input {decl(t)} in_{k}" for k,t in self.inputs.items()]
        ports += [f"output {decl(self.nodes[n].typ)} out_{k}" for k,n in self.outputs.items()]
        ports += ["output out_valid"]
        L=[f"module {module_name} ("+", ".join(ports)+");"]
        sig={}
        delays={}
        def aligned(name, depth):
            n=self.nodes[name]
            s=sig[name]
            for d in range(n.depth+1,depth+1):
                key=(name,d)
                if key not in delays:
                    q=f"d_{name}_{d}"
                    L.append(f"reg {decl(n.typ)} {q};")
                    L.append(f"always @(posedge clk) {q} <= {s};")
                    delays[key]=q
                s=delays[key]
            return s
        for n in self.nodes.values():
            if n.op=="input":
                sig[n.name]="in_"+n.name
                continue
            s="n_"+n.name
            sig[n.name]=s
            if n.op=="slice_bits":
                base=aligned(n.args[0],n.depth)
                lo=n.params[0]
                L.append(f"wire {decl(n.typ)} {s} = {base}[{lo+n.typ.width-1}:{lo}];")
                continue
            a=[aligned(x,n.depth-1) for x in n.args]
            L.append(f"reg {decl(n.typ)} {s};")
            if n.op=="wrap_add":
                L.append(f"always @(posedge clk) {s} <= {a[0]} + {a[1]};")
            elif n.op=="rom_read":
                table=self.roms[n.params[0]]
                at=self.nodes[n.args[0]].typ
                L.append(f"always @(posedge clk) case ({a[0]})")
                for i,v in enumerate(table):
                    L.append(f"    {at.width}'d{i}: {s} <= {n.typ.width}'h{n.typ.raw(v):x};")
                L += [f"    default: {s} <= 0;","endcase"]
            elif n.op=="mul_shift":
                ta,tb=[self.nodes[x].typ for x in n.args]
                # Both operands explicitly signed, zero-extend unsigned ones.
                wa=ta.width+int(not ta.signed)
                wb=tb.width+int(not tb.signed)
                aa=f"$signed({a[0]})" if ta.signed else "$signed({1'b0,"+a[0]+"})"
                bb=f"$signed({a[1]})" if tb.signed else "$signed({1'b0,"+a[1]+"})"
                product=f"prod_{n.name}"
                L.append(f"wire signed [{wa+wb-1}:0] {product} = {aa} * {bb};")
                L.append(f"always @(posedge clk) {s} <= {product} >>> {n.params[0]};")
            else: raise ValueError(n.op)
        for k,n in self.outputs.items():
            L.append(f"assign out_{k} = {aligned(n,self.latency)};")
        L.append(f"reg [{self.latency-1}:0] valid_pipe = 0;")
        if self.latency==1:
            L.append("always @(posedge clk) valid_pipe <= in_valid;")
        else:
            L.append(f"always @(posedge clk) valid_pipe <= {{valid_pipe[{self.latency-2}:0],in_valid}};")
        L += [f"assign out_valid = valid_pipe[{self.latency-1}];","endmodule",""]
        return "\n".join(L)

def parse_dsp(source, roms=None):
    """Parse an explicitly typed SSA graph using the normal CMTZ lexer/parser helpers."""
    p=Parser(tokenize(source))
    def require(ok, msg):
        if not ok: raise ValueError(msg)
    def name(): return p.expect_id()
    def comma(): p.expect("COMMA")
    def integer(): return p.expect_int()
    def typ(width):
        s=name()
        require(s in ("signed","unsigned"),"expected signed or unsigned")
        return Bits(width,s=="signed")
    require(name()=="dsp","expected dsp();")
    p.expect("LPAREN"); p.expect("RPAREN"); p.expect("SEMI")
    nodes={}; outputs={}
    roms={k:tuple(v) for k,v in (roms or {}).items()}
    def parent():
        n=name()
        require(n in nodes,f"undefined value {n}")
        return n
    while not p.at("EOF"):
        op=name()
        p.expect("LPAREN")
        args=(); params=()
        if op=="input_bits":
            w=integer(); comma(); t=typ(w)
            depth=0
            op="input"
        elif op=="wrap_add":
            a=parent(); comma(); b=parent(); args=(a,b)
            t=nodes[a].typ
            require(t==nodes[b].typ,"wrap_add requires identical types")
            depth=max(nodes[a].depth,nodes[b].depth)+1
        elif op=="slice_bits":
            a=parent(); comma(); lo=integer(); comma(); w=integer(); comma(); t=typ(w)
            require(0<=lo and lo+w<=nodes[a].typ.width,"slice out of range")
            args=(a,); params=(lo,); depth=nodes[a].depth
        elif op=="rom_read":
            table=name(); comma(); a=parent(); comma(); w=integer(); comma(); t=typ(w)
            at=nodes[a].typ
            require(not at.signed and at.width<=16,"ROM address must be unsigned <=16 bits")
            require(table in roms and len(roms[table])==1<<at.width,"ROM size must cover every address")
            require(all(isinstance(v,int) and (t.value(v)==v or t.raw(v)==v) for v in roms[table]),"ROM value out of range")
            args=(a,); params=(table,); depth=nodes[a].depth+1
        elif op=="mul_shift":
            a=parent(); comma(); b=parent(); comma(); shift=integer(); comma(); w=integer(); comma(); t=typ(w)
            require(0<=shift<=256,"invalid shift")
            args=(a,b); params=(shift,); depth=max(nodes[a].depth,nodes[b].depth)+1
        elif op=="output_bits":
            a=parent()
        else: raise ValueError(f"unknown DSP op {op}")
        p.expect("RPAREN"); p.expect("KW_AS"); n=name(); p.expect("SEMI")
        require(n not in nodes and n not in outputs,f"duplicate name {n}")
        if op=="output_bits": outputs[n]=a
        else: nodes[n]=Node(n,op,args,t,depth,params)
    require(bool(outputs),"no outputs")
    return DSPProgram(nodes,outputs,roms)
