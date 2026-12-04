import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'src/search.rs'
s = p.read_text()
D = 'crate::diagpc'
R = 'std::sync::atomic::Ordering::Relaxed'


def sub(o, n):
    global s
    assert s.count(o) == 1, o
    s = s.replace(o, n)


sub('    let threats = picker.threats;', f'    let threats = picker.threats;\n    {D}::CUTCNT[ply + 1].store(0, {R});\n    let dttk: usize = match tt_move {{ None => 0, Some(t) if is_capture_move(board, t) => 1, Some(_) => 2 }};')
sub('            let reduced = reduction > 0;', f'            let reduced = reduction > 0;\n            {D}::RED[ply + 1].store(reduction as u64, {R});')
sub('''        let mut drs_above = false;
        if idx == 0 {''', f'''        let mut drs_above = false;
        {D}::RED[ply + 1].store(0, {R});
        if idx == 0 {{''')
sub('''            let n1 = search.nodes;
            if reduced && score > alpha {''', f'''            {D}::RED[ply + 1].store(0, {R});
            let n1 = search.nodes;
            if reduced && score > alpha {{''')
sub('''                let si = match stage {''', f'''                if quiet && dred > 0 {{
                    let ow = match static_eval {{
                        Some(se) if ply >= 1 && search.static_evals[ply - 1] != NO_EVAL => {{
                            let w = se + search.static_evals[ply - 1];
                            if w < -60 {{ 0 }} else if w < -20 {{ 1 }} else if w <= 20 {{ 2 }} else if w <= 60 {{ 3 }} else {{ 4 }}
                        }}
                        _ => 5,
                    }};
                    let cc = {D}::CUTCNT[ply + 1].load({R}) as usize;
                    let hr = {D}::RED[ply].load({R}) as usize;
                    let ttk = dttk;
                    let ib = idx.min(40) / 8;
                    {D}::lf(depth, dnt, &[improving as usize, cc, ow, hr, ttk * 2 + (ib > 1) as usize], score > alpha, drs);
                }}
                let si = match stage {{''')
sub(f'''            {D}::exit(d0, dnt, if idx == 0 {{ {D}::X_FH0 }} else {{ {D}::X_FHL }});''', f'''            {D}::exit(d0, dnt, if idx == 0 {{ {D}::X_FH0 }} else {{ {D}::X_FHL }});
            {D}::CUTCNT[ply].fetch_add(1, {R});''')
p.write_text(s)
print('ok')
