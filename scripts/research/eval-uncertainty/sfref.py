import subprocess, sys, json
# sfref.py fens out.jsonl nodes [pairs.json]: best move + score per FEN; with pairs.json
# ({fen: [moves]}) the score of each listed move (searchmoves) at the same nodes.
fens = [l.strip() for l in open(sys.argv[1]) if l.strip()]
nodes = int(sys.argv[3]); pairs = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
sf = subprocess.Popen(['/opt/homebrew/bin/stockfish'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def cmd(s): sf.stdin.write(s + '\n')
def wait(tok):
    lines = []
    while True:
        l = sf.stdout.readline(); lines.append(l)
        if l.startswith(tok): return lines
cmd('uci'); wait('uciok'); cmd('setoption name Threads value 1'); cmd('setoption name Hash value 64'); cmd('isready'); wait('readyok')
out = open(sys.argv[2], 'a')
def run(fen, extra=''):
    cmd('ucinewgame'); cmd('position fen ' + fen); cmd(f'go nodes {nodes}{extra}')
    ls = wait('bestmove'); sc = None
    for l in ls:
        if ' score ' in l:
            t = l.split(); i = t.index('score')
            sc = int(t[i+2]) if t[i+1] == 'cp' else (30000 if int(t[i+2]) > 0 else -30000)
    return ls[-1].split()[1], sc
for fen in fens:
    if pairs is None:
        bm, sc = run(fen); out.write(json.dumps({'fen': fen, 'best': bm, 'score': sc}) + '\n')
    else:
        for mv in pairs.get(fen, []):
            bm, sc = run(fen, ' searchmoves ' + mv); out.write(json.dumps({'fen': fen, 'move': mv, 'score': sc}) + '\n')
    out.flush()
