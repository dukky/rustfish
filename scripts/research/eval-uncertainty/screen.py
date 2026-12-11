import subprocess, sys, json
# screen.py engine fens out.jsonl arm "opt=val,..." mode(nodes|depth) N
eng, fensp, outp, arm, opts, mode, N = sys.argv[1:8]
fens = [l.strip() for l in open(fensp) if l.strip()]
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def cmd(s): p.stdin.write(s + '\n')
def wait(tok):
    ls = []
    while True:
        l = p.stdout.readline(); ls.append(l)
        if l.startswith(tok): return ls
cmd('uci'); wait('uciok')
for o in ['Threads=1', 'Hash=64'] + [x for x in opts.split(',') if x]:
    k, v = o.split('='); cmd(f'setoption name {k} value {v}')
cmd('isready'); wait('readyok')
out = open(outp, 'a')
for fen in fens:
    cmd('ucinewgame'); cmd('isready'); wait('readyok'); cmd('position fen ' + fen); cmd(f'go {mode} {N}')
    ls = wait('bestmove'); nodes = t = sc = dep = None
    for l in ls:
        tk = l.split()
        if 'nodes' in tk: nodes = int(tk[tk.index('nodes')+1])
        if 'time' in tk: t = int(tk[tk.index('time')+1])
        if 'depth' in tk: dep = int(tk[tk.index('depth')+1])
        if 'score' in tk and tk[tk.index('score')+1] == 'cp': sc = int(tk[tk.index('score')+2])
    out.write(json.dumps({'arm': arm, 'mode': mode, 'fen': fen, 'move': ls[-1].split()[1], 'nodes': nodes, 'time': t, 'depth': dep, 'score': sc}) + '\n'); out.flush()
cmd('quit')
