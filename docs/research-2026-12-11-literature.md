# Literature check, 11 Dec 2026: ML beyond the eval net

A quick web check, not a survey, for the four directions started on 11 Dec. Purpose: find prior
work, proposed-but-untested ideas, and pitfalls. Independent-development rule: these are ideas and
pointers, never code or constants to port.

## Eval-uncertainty-aware search (breakthrough candidate)

- **ProbCut / Multi-ProbCut (Buro)** use the correlation between shallow and deep scores with one
  fixed error term (sigma) per depth pair. No work found with a position-dependent sigma.
  A per-position predicted sigma is the novel part, and ProbCut is its natural first consumer.
  ([ProbCut](https://www.researchgate.net/publication/2808545_ProbCut_An_Effective_Selective_Extension_of_the_alphabeta_Algorithm))
- **Giraffe (Lai 2015)** proposed, but did not pursue, a net with two outputs, a lower and an
  upper bound, trained with asymmetric losses for use in pruning: proposed, untested.
  ([arXiv 1509.01549](https://arxiv.org/pdf/1509.01549))
- **Value-error head:** a chess transformer trains a head to predict the squared error of its value
  output, with the gradient detached so the value is not distorted. That is the recipe for our
  second output.
  ([arXiv 2409.12272](https://arxiv.org/html/2409.12272v1))
- **Baum & Smith, Bayesian game-tree search**, models a distribution per leaf value. It is the
  theoretical ancestor, but O(n^2) and never practical inside alpha-beta.
  ([Baum, AAAI FS-93](https://cdn.aaai.org/Symposia/Fall/1993/FS-93-02/FS93-02-007.pdf))
- **Lc0 PR #796** added the subtree standard deviation of Q as an uncertainty term in UCT. That is
  statistical, not a learned head, and in MCTS, not alpha-beta.
  ([lc0 #796](https://github.com/LeelaChessZero/lc0/pull/796))
- **Support for the premise:** an ACG 2021 study of Lc0 against endgame tablebases found that search
  fixes policy errors where the value head is accurate, and hurts where value error is high.
  ([ACG 2021](https://icga.org/wp-content/uploads/2021/11/ACG_2021_paper_13.pdf))

Verdict: no learned, per-position uncertainty used to set alpha-beta pruning margins found. It looks
novel in this form.

## Learned time management

- **Russell & Wefald, rational metareasoning:** the stop decision is a value-of-computation
  question: the expected gain from continuing against the time cost. Use "eval loss of stopping now"
  as the target, not only "will the move change", and a single tunable trade-off.
  ([IJCAI 1989](https://ijcai.org/proceedings/1989/53))
- **CTM Net (Rheude et al. 2021)** is a neural time manager trained on human games, outside the
  engine. No published comparison with tuned engine time management, so an engine-internal learned
  rule beating a tuned one would be new.
  ([paper](https://ml-research.github.io/papers/rheude2021time.pdf))
- **Lc0 "futile search aversion"** stops when the runner-up cannot catch up within the remaining
  budget. A useful feature: the node share of the best move against the second.
  ([Lc0 blog](https://lczero.org/blog/2018/09/time-management/))

## Training-data selection

- **Study of the Proper NNUE Dataset:** random position/score pairs train worse; quiet positions
  and filtering tactically unstable ones help.
  ([arXiv 2412.17948](https://arxiv.org/pdf/2412.17948))
- **Kaggle FIDE/Google efficiency challenge, 1st place:** data selection was the biggest lever, and
  training on weaker data first, then the strongest last, beat strongest-from-the-start. A
  curriculum arm is worth testing.
  ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st))
- **Pitfall:** sigmoid-scaled losses are almost flat beyond about +-800 cp, so raw per-position loss
  underrates large-eval positions. Normalise or bucket by eval before selecting.
  ([coeusyk issue 353](https://github.com/coeusyk/chess-engine/issues/353))
- No published test of loss-based sampling for NNUE found.

## Learned search rules (pruning, reductions, ordering)

Nothing new found beyond what our own tests showed (LMR kill test: 1.7% precision; ordering oracle:
2-5% nodes). Older alpha-beta work cites best-first alpha-beta, better transposition use and
aspiration under real-time limits as the frontier.
([Schaeffer](https://liacs.leidenuniv.nl/~plaata1/papers/acm-final.pdf))
