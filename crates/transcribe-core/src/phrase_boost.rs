//! Token-level phrase boosting for greedy decoders (port of
//! transcribe-phrase-boost.cpp).
//!
//! The caller's vocabulary terms, tokenized, become an Aho-Corasick automaton
//! over token ids. A greedy decoder keeps one automaton state and, before
//! each argmax, adds to every candidate token the score emitting it would
//! earn:
//!
//! - a token that extends the current partial match earns `score` (not the
//!   first token of a term: it is often a short, common word start, and a
//!   bonus there rewrites ordinary words);
//! - a token that breaks the match gives back what the unfinished match
//!   earned, and may start a new match through the failure links;
//! - a completed term keeps its bonus.
//!
//! The blank token never moves the automaton and is never adjusted.

#[derive(Debug, Clone, Default)]
struct Node {
    /// Sorted by token.
    children: Vec<(i32, usize)>,
    fail: usize,
    /// Bonus a partial match to here has collected.
    earned: f32,
    /// Part of `earned` that completed terms keep.
    locked: f32,
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    token: i32,
    target: usize,
    delta: f32,
}

#[derive(Debug, Clone, Default)]
pub struct PhraseBoost {
    nodes: Vec<Node>,
    /// Every transition out of every state, resolved through the failure
    /// chain; sorted by token.
    edges: Vec<Vec<Edge>>,
}

pub const ROOT: usize = 0;

impl PhraseBoost {
    /// Build the automaton. Empty phrases are ignored; duplicates merge.
    /// `score` is in logit units.
    pub fn new(phrases: &[Vec<i32>], score: f32) -> Self {
        let mut nodes = vec![Node::default()];
        let mut end = vec![false];
        let child = |nodes: &[Node], state: usize, token: i32| -> Option<usize> {
            let c = &nodes[state].children;
            c.binary_search_by_key(&token, |p| p.0).ok().map(|i| c[i].1)
        };
        for phrase in phrases.iter().filter(|p| !p.is_empty()) {
            let mut state = ROOT;
            for &token in phrase {
                state = match child(&nodes, state, token) {
                    Some(next) => next,
                    None => {
                        let next = nodes.len();
                        let earned = nodes[state].earned + if state == ROOT { 0.0 } else { score };
                        nodes.push(Node { earned, ..Default::default() });
                        end.push(false);
                        let at = nodes[state].children.partition_point(|p| p.0 < token);
                        nodes[state].children.insert(at, (token, next));
                        next
                    }
                };
            }
            end[state] = true;
        }

        // Failure links and kept bonuses, breadth first: a node's parent and
        // its failure target are finished before it.
        let mut queue = std::collections::VecDeque::new();
        for (_, c) in nodes[ROOT].children.clone() {
            nodes[c].fail = ROOT;
            nodes[c].locked = if end[c] { nodes[c].earned } else { 0.0 };
            queue.push_back(c);
        }
        while let Some(u) = queue.pop_front() {
            for (token, v) in nodes[u].children.clone() {
                let mut f = nodes[u].fail;
                while f != ROOT && child(&nodes, f, token).is_none() {
                    f = nodes[f].fail;
                }
                nodes[v].fail = child(&nodes, f, token).filter(|&t| t != v).unwrap_or(ROOT);
                nodes[v].locked = if end[v] { nodes[v].earned } else { nodes[u].locked };
                queue.push_back(v);
            }
        }

        let mut edges: Vec<Vec<Edge>> = vec![Vec::new(); nodes.len()];
        for s in 0..nodes.len() {
            let mut f = s;
            loop {
                for &(token, target) in &nodes[f].children {
                    let at = edges[s].partition_point(|e| e.token < token);
                    if edges[s].get(at).is_some_and(|e| e.token == token) {
                        continue; // the deepest match wins
                    }
                    // Extending keeps everything earned; falling back gives
                    // back the unfinished part and keeps completed terms.
                    let delta = nodes[target].earned - nodes[s].earned + if f == s { 0.0 } else { nodes[s].locked };
                    edges[s].insert(at, Edge { token, target, delta });
                }
                if f == ROOT {
                    break;
                }
                f = nodes[f].fail;
            }
        }
        PhraseBoost { nodes, edges }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    fn edge(&self, state: usize, token: i32) -> Option<&Edge> {
        let out = &self.edges[state];
        out.binary_search_by_key(&token, |e| e.token).ok().map(|i| &out[i])
    }

    /// The state after emitting `token` from `state`.
    pub fn next(&self, state: usize, token: i32) -> usize {
        self.edge(state, token).map_or(ROOT, |e| e.target)
    }

    /// The score emitting `token` from `state` earns.
    pub fn delta(&self, state: usize, token: i32) -> f32 {
        self.edge(state, token).map_or(self.nodes[state].locked - self.nodes[state].earned, |e| e.delta)
    }

    /// Add to `logits` the score each non-blank token would earn from `state`.
    pub fn apply(&self, state: usize, logits: &mut [f32], blank: usize) {
        let base = self.nodes[state].locked - self.nodes[state].earned;
        if base != 0.0 {
            for (t, l) in logits.iter_mut().enumerate() {
                if t != blank {
                    *l += base;
                }
            }
        }
        for e in &self.edges[state] {
            if e.token >= 0 && (e.token as usize) < logits.len() && e.token as usize != blank {
                logits[e.token as usize] += e.delta - base;
            }
        }
    }

    /// Greedy pick with boosting. The model alone decides between blank and
    /// a token: only when its own argmax emits something does the vocabulary
    /// re-rank the non-blank tokens, so biasing changes which word is
    /// written, never whether one is.
    pub fn biased_argmax(&self, state: usize, logits: &[f32], blank: usize, scratch: &mut Vec<f32>) -> usize {
        let argmax = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        let unbiased = argmax(logits);
        if self.is_empty() || unbiased == blank {
            return unbiased;
        }
        scratch.clear();
        scratch.extend_from_slice(logits);
        self.apply(state, scratch, blank);
        if blank < scratch.len() {
            scratch[blank] = f32::NEG_INFINITY;
        }
        argmax(scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Total bonus of emitting `tokens` from the root.
    fn total(b: &PhraseBoost, tokens: &[i32]) -> f32 {
        let mut state = ROOT;
        let mut sum = 0.0;
        for &t in tokens {
            sum += b.delta(state, t);
            state = b.next(state, t);
        }
        sum
    }

    #[test]
    fn bonus_accounting() {
        // Terms [1 2 3] and [2 3 4 5], score 3.
        let b = PhraseBoost::new(&[vec![1, 2, 3], vec![2, 3, 4, 5], vec![]], 3.0);
        assert!(!b.is_empty() && PhraseBoost::new(&[], 3.0).is_empty());
        // The first token of a term earns nothing; each further one earns 3.
        assert_eq!(total(&b, &[1]), 0.0);
        assert_eq!(total(&b, &[1, 2]), 3.0);
        // A completed term keeps its bonus whatever follows.
        assert_eq!(total(&b, &[1, 2, 3]), 6.0);
        assert_eq!(total(&b, &[1, 2, 3, 9]), 6.0);
        // A broken match gives the unfinished part back.
        assert_eq!(total(&b, &[1, 2, 9]), 0.0);
        assert_eq!(total(&b, &[2, 3, 4, 9]), 0.0);
        // Overlap: after [1 2 3], 4 continues [2 3 4 5] through the failure link.
        assert_eq!(total(&b, &[1, 2, 3, 4, 5]), 6.0 + 9.0 - 6.0 + 6.0);
        // Unrelated tokens never move anything.
        assert_eq!(total(&b, &[7, 8, 9]), 0.0);
    }

    #[test]
    fn apply_matches_delta_and_skips_blank() {
        let b = PhraseBoost::new(&[vec![1, 2, 3], vec![2, 4]], 3.0);
        for state in 0..b.nodes.len() {
            let mut logits = vec![0.0f32; 6];
            b.apply(state, &mut logits, 0);
            assert_eq!(logits[0], 0.0);
            for t in 1..6 {
                assert_eq!(logits[t], b.delta(state, t as i32), "state {state} token {t}");
            }
        }
    }

    #[test]
    fn biased_argmax_only_reranks_emissions() {
        let b = PhraseBoost::new(&[vec![1, 2]], 3.0);
        let mut scratch = Vec::new();
        let state = b.next(ROOT, 1);
        // Token 3 leads token 2 by less than the bonus: the term wins.
        assert_eq!(b.biased_argmax(state, &[0.0, 0.0, 1.0, 2.5], 0, &mut scratch), 2);
        // By more than the bonus: the model's choice stands.
        assert_eq!(b.biased_argmax(state, &[0.0, 0.0, 1.0, 4.5], 0, &mut scratch), 3);
        // The model chose blank: nothing is emitted, whatever the bonus.
        assert_eq!(b.biased_argmax(state, &[5.0, 0.0, 4.9, 1.0], 0, &mut scratch), 0);
    }
}
