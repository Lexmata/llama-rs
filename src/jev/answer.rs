//! Calibrated confidence, score-level rescaling and answer building.

use indexmap::IndexMap;

use super::JevError;
use super::prompt::{Kind, RenderedQuestion};
use super::protocol::Answer;

/// Confidence `1 - H(p)/ln(K)` with `K = p.len()`; `K <= 1` gives 1.0.
pub fn confidence(p: &[f64]) -> f64 {
    let k = p.len();
    if k <= 1 {
        return 1.0;
    }
    let h: f64 = p.iter().filter(|&&x| x > 0.0).map(|&x| -x * x.ln()).sum();
    (1.0 - h / (k as f64).ln()).clamp(0.0, 1.0)
}

/// Number of score levels the model was trained with.
const MODEL_LEVELS: usize = 6;

/// Redistribute the model's 6-level distribution onto `n` caller levels.
///
/// Level `i` sits at position `i/5` on `[0,1]`; its mass is split linearly
/// between the two nearest caller levels at positions `j/(n-1)`. Identity for
/// `n == 6`. Preserves total mass and the mean position.
pub fn rescale_levels(p6: &[f64], n: usize) -> Vec<f64> {
    if n == p6.len() {
        return p6.to_vec();
    }
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![p6.iter().sum()];
    }
    let denom = p6.len().saturating_sub(1).max(1);
    let mut q = vec![0.0; n];
    for (i, &m) in p6.iter().enumerate() {
        let num = i * (n - 1);
        let lo = num / denom;
        let frac = (num % denom) as f64 / denom as f64;
        q[lo] += m * (1.0 - frac);
        if frac > 0.0 && lo + 1 < n {
            q[lo + 1] += m * frac;
        }
    }
    q
}

/// Build the wire answer for a rendered question from head probabilities.
///
/// For score questions `probs` is the model's 6-level distribution, rescaled
/// to the caller's level count. Noul expects `[P(false), P(true)]`.
///
/// Fails with `JevError::Inference` if `probs` has the wrong length (noul 2,
/// score 6, choice one per label) or contains a non-finite value.
pub fn build_answer(rq: &RenderedQuestion, probs: &[f64]) -> Result<Answer, JevError> {
    let expected = match rq.kind {
        Kind::Noul => 2,
        Kind::Score => MODEL_LEVELS,
        Kind::Choice => rq.labels.len(),
    };
    if probs.len() != expected || expected == 0 {
        return Err(JevError::Inference(format!(
            "decision head returned {} probabilities for a {} question, expected {expected}",
            probs.len(),
            rq.kind.as_str()
        )));
    }
    if probs.iter().any(|p| !p.is_finite()) {
        return Err(JevError::Inference(
            "decision head returned a non-finite probability".into(),
        ));
    }
    Ok(match rq.kind {
        Kind::Noul => Answer::Noul {
            noul: probs.get(1).copied().unwrap_or(0.0),
        },
        Kind::Choice => {
            let mut best = 0;
            for (i, &p) in probs.iter().enumerate() {
                if p > probs[best] {
                    best = i;
                }
            }
            let mut map = IndexMap::new();
            for (label, &p) in rq.labels.iter().zip(probs) {
                map.insert(label.clone(), p);
            }
            Answer::Choice {
                choice: rq.labels.get(best).cloned().unwrap_or_default(),
                probabilities: map,
                confidence: confidence(probs),
            }
        }
        Kind::Score => {
            let q = rescale_levels(probs, rq.labels.len());
            let mut legend = IndexMap::new();
            let mut probabilities = IndexMap::new();
            for (j, label) in rq.labels.iter().enumerate() {
                legend.insert(j.to_string(), label.clone());
                probabilities.insert(j.to_string(), q.get(j).copied().unwrap_or(0.0));
            }
            let score = q.iter().enumerate().map(|(j, &p)| j as f64 * p).sum();
            Answer::Score {
                score,
                legend,
                probabilities,
                confidence: confidence(&q),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rq(kind: Kind, labels: &[&str]) -> RenderedQuestion {
        RenderedQuestion {
            kind,
            question: String::new(),
            option_lines: Vec::new(),
            labels: labels.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn confidence_bounds() {
        assert!((confidence(&[0.0, 1.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!(confidence(&[0.25; 4]).abs() < 1e-12);
        assert_eq!(confidence(&[1.0]), 1.0);
    }

    #[test]
    fn rescale_identity_for_six() {
        let p = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1];
        assert_eq!(rescale_levels(&p, 6), p.to_vec());
    }

    #[test]
    fn rescale_preserves_mean() {
        let raw = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
        let total: f64 = raw.iter().sum();
        let p: Vec<f64> = raw.iter().map(|x| x / total).collect();
        let mean6: f64 = p
            .iter()
            .enumerate()
            .map(|(i, &x)| i as f64 * x)
            .sum::<f64>()
            / 5.0;
        for n in [2usize, 3, 10] {
            let q = rescale_levels(&p, n);
            let meann: f64 = q
                .iter()
                .enumerate()
                .map(|(j, &x)| j as f64 * x)
                .sum::<f64>()
                / (n - 1) as f64;
            assert!((meann - mean6).abs() < 1e-12, "n={n}");
            assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn rescale_two_levels() {
        let q = rescale_levels(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 2);
        assert_eq!(q, vec![0.0, 1.0]);
        let q = rescale_levels(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2);
        assert_eq!(q, vec![1.0, 0.0]);
    }

    #[test]
    fn noul_answer_is_p_true() {
        match build_answer(&rq(Kind::Noul, &["false", "true"]), &[0.25, 0.75]).unwrap() {
            Answer::Noul { noul } => assert_eq!(noul, 0.75),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn choice_answer_uses_caller_names_in_order() {
        let r = rq(Kind::Choice, &["é:x", "b\nc", "a"]);
        match build_answer(&r, &[0.2, 0.7, 0.1]).unwrap() {
            Answer::Choice {
                choice,
                probabilities,
                confidence,
            } => {
                assert_eq!(choice, "b\nc");
                let keys: Vec<&str> = probabilities.keys().map(|s| s.as_str()).collect();
                assert_eq!(keys, vec!["é:x", "b\nc", "a"]);
                assert!(confidence > 0.0 && confidence < 1.0);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn score_answer_legend_and_expected_value() {
        let r = rq(Kind::Score, &["low", "mid", "high"]);
        let p6 = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1];
        match build_answer(&r, &p6).unwrap() {
            Answer::Score {
                score,
                legend,
                probabilities,
                ..
            } => {
                let l: Vec<(&str, &str)> = legend
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .collect();
                assert_eq!(l, vec![("0", "low"), ("1", "mid"), ("2", "high")]);
                let q = rescale_levels(&p6, 3);
                let want: f64 = q.iter().enumerate().map(|(j, &x)| j as f64 * x).sum();
                assert!((score - want).abs() < 1e-12);
                assert_eq!(probabilities.len(), 3);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn build_answer_rejects_wrong_length() {
        assert!(build_answer(&rq(Kind::Noul, &["false", "true"]), &[]).is_err());
        assert!(build_answer(&rq(Kind::Score, &["a", "b", "c"]), &[0.2; 5]).is_err());
        assert!(build_answer(&rq(Kind::Choice, &["a", "b", "c"]), &[0.5, 0.5]).is_err());
    }

    #[test]
    fn build_answer_rejects_nan() {
        assert!(build_answer(&rq(Kind::Noul, &["false", "true"]), &[f64::NAN, 0.5]).is_err());
        assert!(build_answer(&rq(Kind::Choice, &["a", "b"]), &[f64::INFINITY, 0.0]).is_err());
    }
}
