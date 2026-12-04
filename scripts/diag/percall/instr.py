import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'src/search.rs'
full = p.read_text()
a = full.index("fn negamax_body(")
b = full.index("\npub(crate) fn qsearch_gap", a)
pre, s, post = full[:a], full[a:b], full[b:]


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"anchor {n}x: {old[:90]!r}")
    s = s.replace(old, new)


D = "crate::diagpc"
R = "std::sync::atomic::Ordering::Relaxed"


def nodever(kind, salt, flag, lo, hi, err, big):
    return f"""
                if {D}::sample(key, {salt}) {{
                    {D}::VERIFYING.fetch_add(1, {R});
                    let n0 = search.nodes;
                    {D}::NOPRUNE[ply].store(dnp | {D}::{flag}, {R});
                    let v = negamax(board, d0 - in_check as i32, {lo}, {hi}, ply, search, engine, rep_stack, key, prev_move, allow_null, Some(in_check), cut_node);
                    {D}::add(&{D}::SUB, {D}::M_VERIFY, search.nodes - n0);
                    {D}::VERIFYING.fetch_sub(1, {R});
                    {D}::verified({D}::{kind}, d0, {err}, {big});
                }}"""


sub("""    if depth <= 0 {
        return quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
    }

    let alpha_orig = alpha;""", f"""    let dnt: usize = if search.excluded[ply].is_some() {{ 3 }} else if beta - alpha > 1 {{ 0 }} else if cut_node {{ 1 }} else {{ 2 }};
    let d0 = depth;
    {D}::add(&{D}::NODE, {D}::db(depth) * {D}::NT + dnt, 1);
    if depth <= 0 {{
        {D}::exit(0, dnt, {D}::X_QS);
        return quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
    }}
    let dnp = {D}::NOPRUNE[ply].swap(0, {R});

    let alpha_orig = alpha;""")
sub("""            match entry.bound {
                Bound::Exact => return tt_score,
                Bound::Lower if tt_score >= beta => return tt_score,
                Bound::Upper if tt_score <= alpha => return tt_score,
                _ => {}
            }""", f"""            let cut = match entry.bound {{
                Bound::Exact => true,
                Bound::Lower => tt_score >= beta,
                Bound::Upper => tt_score <= alpha,
            }};
            if cut {{
                {D}::exit(d0, dnt, {D}::X_TT);
                return tt_score;
            }}""")
sub("""            if se + margin <= alpha {
                return quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
            }""", f"""            if se + margin <= alpha && dnp & {D}::NP_RAZOR == 0 {{
                let q = quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
                {D}::prune({D}::P_RAZOR, d0);
                if q <= alpha {{{nodever("P_RAZOR", 1, "NP_RAZOR", "alpha", "alpha + 1", "v > alpha", "v > alpha + 100")}
                }}
                {D}::exit(d0, dnt, {D}::X_RAZOR);
                return q;
            }}""")
sub("""            if se - margin >= beta {
                return se;
            }""", f"""            if se - margin >= beta && dnp & {D}::NP_RFP == 0 {{
                {D}::prune({D}::P_RFP, d0);{nodever("P_RFP", 2, "NP_RFP", "beta - 1", "beta", "v < beta", "v < beta - 100")}
                {D}::exit(d0, dnt, {D}::X_RFP);
                return se;
            }}""")
sub("""    if allow_null && excluded.is_none() && depth >= 3 && !in_check && beta - alpha <= 1 {""",
    f"""    if allow_null && excluded.is_none() && depth >= 3 && !in_check && beta - alpha <= 1 && dnp & {D}::NP_NMP == 0 {{""")
sub("""            let reduction = params.null_reduction_base + depth / params.null_reduction_depth_div;
            let score = -negamax(""", f"""            let reduction = params.null_reduction_base + depth / params.null_reduction_depth_div;
            {D}::add(&{D}::NMP, {D}::db(d0) * 2, 1);
            let n0 = search.nodes;
            let score = -negamax(""")
sub("""            rep_stack.pop();
            search.null_idx = null_idx_before;
""", f"""            rep_stack.pop();
            search.null_idx = null_idx_before;
            {D}::add(&{D}::SUB, {D}::M_NMP, search.nodes - n0);
""")
# NMP verify must run after board is restored: hook at the score >= beta test (board restored above it)
sub("""            if score >= beta {
                // A mate found after passing""", f"""            if score >= beta {{
                {D}::add(&{D}::NMP, {D}::db(d0) * 2 + 1, 1);
                {D}::prune({D}::P_NMP, d0);{nodever("P_NMP", 3, "NP_NMP", "beta - 1", "beta", "v < beta", "v < beta - 100")}
                {D}::exit(d0, dnt, {D}::X_NMP);
                // A mate found after passing""")
sub("""    if !in_check
        && excluded.is_none()
        && beta - alpha <= 1
        && depth >= PROBCUT_MIN_DEPTH""", f"""    if !in_check
        && excluded.is_none()
        && dnp & {D}::NP_PC == 0
        && beta - alpha <= 1
        && depth >= PROBCUT_MIN_DEPTH""")
sub("""            let see_threshold = probcut_beta - se;""", f"""            let see_threshold = probcut_beta - se;
            {D}::add(&{D}::PC, {D}::db(d0) * 4, 1);""")
sub("""                rep_stack.push(child_key);
                let mut score = -quiescence(
                    board,
                    -probcut_beta,""", f"""                rep_stack.push(child_key);
                {D}::add(&{D}::PC, {D}::db(d0) * 4 + 1, 1);
                let n0 = search.nodes;
                let mut score = -quiescence(
                    board,
                    -probcut_beta,""")
sub("""                if score >= probcut_beta && !search.stop {
                    score = -negamax(""", f"""                {D}::add(&{D}::SUB, {D}::M_PCQ, search.nodes - n0);
                let n0 = search.nodes;
                if score >= probcut_beta && !search.stop {{
                    {D}::add(&{D}::PC, {D}::db(d0) * 4 + 2, 1);
                    score = -negamax(""")
sub("""                rep_stack.pop();
                board.undo_move(mv, undo);
                if search.stop {
                    return 0;
                }
                if score >= probcut_beta {""", f"""                rep_stack.pop();
                board.undo_move(mv, undo);
                {D}::add(&{D}::SUB, {D}::M_PCS, search.nodes - n0);
                if search.stop {{
                    return 0;
                }}
                if score >= probcut_beta {{
                    {D}::add(&{D}::PC, {D}::db(d0) * 4 + 3, 1);
                    {D}::prune({D}::P_PC, d0);{nodever("P_PC", 4, "NP_PC", "beta - 1", "beta", "v < beta", "v < beta - 100")}
                    {D}::exit(d0, dnt, {D}::X_PC);""")
sub("""    if picker.is_empty() {
        if in_check {
            return -MATE_SCORE + ply as i32;
        }
        return 0;
    }

    let threats = picker.threats;""", f"""    if picker.is_empty() {{
        {D}::exit(d0, dnt, {D}::X_OTHER);
        if in_check {{
            return -MATE_SCORE + ply as i32;
        }}
        return 0;
    }}
    if dnt < 3 {{
        {D}::add(&{D}::MV, ({D}::db(d0) * 3 + dnt) * 2, 1);
    }}

    let threats = picker.threats;""")
sub("""                    let singular_beta = tt_score - crate::tunables::se_margin_per_depth_16() * depth / 16;
                    search.excluded[ply] = Some(mv);""", f"""                    let singular_beta = tt_score - crate::tunables::se_margin_per_depth_16() * depth / 16;
                    search.excluded[ply] = Some(mv);
                    {D}::add(&{D}::SE, {D}::db(depth) * 4, 1);
                    let n0 = search.nodes;""")
sub("""                    search.excluded[ply] = None;
                    if search.stop {
                        return 0;
                    }
                    if s < singular_beta {
                        extension = 1;
                    } else if singular_beta >= beta && beta - alpha <= 1 {
                        // Multi-cut: the TT move and at least one alternative
                        // both beat beta.
                        return singular_beta;
                    } else if tt_score >= beta {""", f"""                    search.excluded[ply] = None;
                    {D}::add(&{D}::SUB, {D}::M_SEV, search.nodes - n0);
                    if search.stop {{
                        return 0;
                    }}
                    if s < singular_beta {{
                        {D}::add(&{D}::SE, {D}::db(depth) * 4 + 1, 1);
                        extension = 1;
                    }} else if singular_beta >= beta && beta - alpha <= 1 {{
                        // Multi-cut: the TT move and at least one alternative
                        // both beat beta.
                        {D}::add(&{D}::SE, {D}::db(depth) * 4 + 2, 1);
                        {D}::exit(d0, dnt, {D}::X_MC);
                        return singular_beta;
                    }} else if tt_score >= beta {{
                        {D}::add(&{D}::SE, {D}::db(depth) * 4 + 3, 1);""")


def ver(kind, salt):
    return f"""
                if {D}::sample(key ^ ((mv.from as u64) << 8 | mv.to as u64), {salt}) {{
                    {D}::VERIFYING.fetch_add(1, {R});
                    let n0 = search.nodes;
                    let undo = board.make_move(mv);
                    let ck = child_hash(key, board, mv, undo, &engine.zobrist);
                    rep_stack.push(ck);
                    let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, ck, Some(mv), true, None, !cut_node);
                    rep_stack.pop();
                    board.undo_move(mv, undo);
                    {D}::add(&{D}::SUB, {D}::M_VERIFY, search.nodes - n0);
                    {D}::VERIFYING.fetch_sub(1, {R});
                    {D}::verified({D}::{kind}, depth, v > alpha, v >= beta);
                }}"""


sub("""            if idx >= limit.max(1) {
                continue;
            }""", f"""            if idx >= limit.max(1) {{
                {D}::prune({D}::P_LMP, depth);{ver("P_LMP", 5)}
                continue;
            }}""")
sub("""                if !ci.gives_check(board, mv) {
                    best = best.max(futility_value);
                    continue;
                }""", f"""                if !ci.gives_check(board, mv) {{
                    best = best.max(futility_value);
                    {D}::prune({D}::P_FUT, depth);{ver("P_FUT", 6)}
                    continue;
                }}""")
sub("""            && !see_ge(board, mv, -crate::tunables::see_quiet_margin() * depth * depth)
        {
            continue;
        }""", f"""            && !see_ge(board, mv, -crate::tunables::see_quiet_margin() * depth * depth)
        {{
            {D}::prune({D}::P_SEEQ, depth);{ver("P_SEEQ", 7)}
            continue;
        }}""")
sub("""                -crate::tunables::see_capture_margin() * depth - capture_history_score(engine, side, board, mv) / CAPTURE_HISTORY_SEE_DIV,
            )
        {
            continue;
        }""", f"""                -crate::tunables::see_capture_margin() * depth - capture_history_score(engine, side, board, mv) / CAPTURE_HISTORY_SEE_DIV,
            )
        {{
            {D}::prune({D}::P_SEEC, depth);{ver("P_SEEC", 8)}
            continue;
        }}""")
sub("""        let mut score;
        if idx == 0 {
            score = -negamax(""", f"""        let mut score;
        let nmv0 = search.nodes;
        let mut dred = 0i32;
        let mut drs = false;
        let mut drs_above = false;
        if idx == 0 {{
            score = -negamax(""")
sub("""            let reduced = reduction > 0;
            let reduced_depth = (depth - 1 - reduction).max(0);
""", f"""            let reduced = reduction > 0;
            let reduced_depth = (depth - 1 - reduction).max(0);
            dred = reduction;
            let n1 = search.nodes;
""")
sub("""            if reduced && score > alpha {
                score = -negamax(""", f"""            {D}::add(&{D}::SUB, if reduced {{ {D}::M_LMR1 }} else {{ {D}::M_NORED }}, search.nodes - n1);
            if reduced && score <= alpha && !search.stop && {D}::sample(child_key, 9) {{
                {D}::prune({D}::P_LMR, depth);
                {D}::VERIFYING.fetch_add(1, {R});
                let n0 = search.nodes;
                let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, child_key, Some(mv), true, Some(gives_check), !cut_node);
                {D}::add(&{D}::SUB, {D}::M_VERIFY, search.nodes - n0);
                {D}::VERIFYING.fetch_sub(1, {R});
                {D}::verified({D}::P_LMR, depth, v > alpha, v >= beta);
            }}
            let n1 = search.nodes;
            if reduced && score > alpha {{
                drs = true;
                score = -negamax(""")
sub("""            if score > alpha && score < beta {
                score = -negamax(""", f"""            if drs {{
                drs_above = score > alpha;
                {D}::add(&{D}::SUB, {D}::M_LMRRS, search.nodes - n1);
            }}
            let n1 = search.nodes;
            if score > alpha && score < beta {{
                score = -negamax(""")
sub("""                    false,
                );
            }
        }

        rep_stack.pop();
        board.undo_move(mv, undo);
""", f"""                    false,
                );
                {D}::add(&{D}::SUB, {D}::M_PVSRS, search.nodes - n1);
            }}
        }}
        if idx == 0 {{
            {D}::add(&{D}::SUB, {D}::M_FIRST, search.nodes - nmv0);
        }}
        if dnt < 3 {{
            {D}::add(&{D}::MV, ({D}::db(d0) * 3 + dnt) * 2 + 1, 1);
            if idx > 0 {{
                let sb = (({D}::db(depth) * 3 + dnt) * {D}::RB + {D}::rb(dred)) * 4;
                {D}::add(&{D}::LMR, sb, 1);
                if drs {{ {D}::add(&{D}::LMR, sb + 1, 1); }}
                if drs_above {{ {D}::add(&{D}::LMR, sb + 2, 1); }}
                if score >= beta && !search.stop {{ {D}::add(&{D}::LMR, sb + 3, 1); }}
                let si = match stage {{ Stage::Tt => 0, Stage::GoodCapture => 1, Stage::PriorityQuiet => 2, Stage::Quiet => 3, Stage::BadCapture => 4 }};
                let gb = ({D}::db(depth) * {D}::ST + si) * 3;
                {D}::add(&{D}::STG, gb, 1);
                if score >= beta {{ {D}::add(&{D}::STG, gb + 1, 1); }}
                {D}::add(&{D}::STG, gb + 2, search.nodes - nmv0);
            }}
        }}

        rep_stack.pop();
        board.undo_move(mv, undo);
""")
sub("""        if alpha >= beta {
            let bonus = history_bonus(depth);""", f"""        if alpha >= beta {{
            {D}::exit(d0, dnt, if idx == 0 {{ {D}::X_FH0 }} else {{ {D}::X_FHL }});
            let bonus = history_bonus(depth);""")
sub("""    if excluded.is_some() {
        // Only the excluded move was legal""", f"""    if dnt == 2 && best <= alpha_orig {{
        if let Some(se) = static_eval {{
            let i = {D}::db(d0) * 2;
            {D}::FL[i].fetch_add(1, {R});
            {D}::FL[i + 1].fetch_add((se - best).clamp(-1000, 1000) as i64, {R});
        }}
    }}
    {D}::exit(d0, dnt, if best <= alpha_orig {{ {D}::X_FL }} else {{ {D}::X_EX }});
    if excluded.is_some() {{
        // Only the excluded move was legal""")

q0 = post.index("fn quiescence(")
qs = post[q0:]


def qsub(old, new):
    global qs
    assert old in qs, old
    qs = qs.replace(old, new, 1)


qsub("""    search.nodes += 1;""", f"""    search.nodes += 1;
    {D}::add(&{D}::QS, 0, 1);""")
qsub("""                Bound::Exact => return tt_score,""", f"""                Bound::Exact => {{ {D}::add(&{D}::QS, 1, 1); return tt_score }}""")
qsub("""        if stand_pat >= beta {
            return stand_pat;""", f"""        if stand_pat >= beta {{
            {D}::add(&{D}::QS, 2, 1);
            return stand_pat;""")
qsub("""        let score = -quiescence(board, -beta, -alpha, search""", f"""        {D}::add(&{D}::QS, 3, 1);
        let score = -quiescence(board, -beta, -alpha, search""")
qsub("""        if score >= beta {
            engine""", f"""        if score >= beta {{
            {D}::add(&{D}::QS, 4, 1);
            engine""")
post = post[:q0] + qs
p.write_text(pre + s + post)
print("ok")
