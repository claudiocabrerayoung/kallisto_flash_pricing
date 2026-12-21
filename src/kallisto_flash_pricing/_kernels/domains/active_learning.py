r"""
Active Learning Domain and Solvers for Sequential Decision Analytics.

Extracted from:
- Burr Settles (2012), "Active Learning", Synthesis Lectures on Artificial Intelligence
  and Machine Learning, Morgan & Claypool Publishers.
  * Chapter 2: Uncertainty Sampling (Least Confident, Margin, Entropy)
  * Chapter 3: Query by Committee (Vote Entropy, Soft Vote Entropy, KL Divergence, Variance)
  * Chapter 4: Minimizing Expected Error and Variance (Expected Error Reduction, 0/1-Loss, Log-Loss)
  * Expected Model Change / Expected Gradient Length (Settles et al., 2008)
- Warren B. Powell (2022), "Reinforcement Learning and Stochastic Optimization",
  * Chapter 9: Modeling Dynamic Programs (Belief State B_t, Decision x_t, Exogenous Info W_{t+1})
  * Epistemic Belief Updates under Censored Demand and Partial Observability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from kallisto_flash_pricing._kernels.core.powell_core import BeliefState


class ActiveLearningStrategy(str, Enum):
    """Enumeration of active learning query heuristics from Settles (2012)."""

    LEAST_CONFIDENT = "least_confident"
    MARGIN = "margin"
    ENTROPY = "entropy"
    VOTE_ENTROPY = "vote_entropy"
    SOFT_VOTE_ENTROPY = "soft_vote_entropy"
    KL_DIVERGENCE = "kl_divergence"
    JENSEN_SHANNON_DIVERGENCE = "jensen_shannon_divergence"
    COMMITTEE_VARIANCE = "committee_variance"
    EXPECTED_ERROR_REDUCTION_01 = "expected_error_reduction_01"
    EXPECTED_ERROR_REDUCTION_LOGLOSS = "expected_error_reduction_logloss"
    EXPECTED_GRADIENT_LENGTH = "expected_gradient_length"
    EXPECTED_MODEL_CHANGE = "expected_model_change"


# ===========================================================================
# 1. Uncertainty Sampling (Settles 2012, Chapter 2)
# ===========================================================================


class UncertaintySamplingQueryStrategy:
    """
    Implements pool-based and stream-based Uncertainty Sampling query strategies.
    Reference: Settles (2012), Section 2.3 'Measures of Uncertainty', Equations 2.1 - 2.3.
    """

    @staticmethod
    def least_confident(probabilities: Sequence[float]) -> float:
        r"""
        Computes the Least Confident uncertainty score (Settles Eq 2.1):
        x^*_{LC} = \arg\max_x (1 - P_\theta(\hat{y}|x))
        where \hat{y} = \arg\max_y P_\theta(y|x).

        Args:
            probabilities: Posterior probability distribution P(Y|x) over classes.

        Returns:
            Uncertainty score in [0, 1]. Higher indicates greater uncertainty.
        """
        if not probabilities:
            return 0.0
        max_prob = max(probabilities)
        # Expected 0/1-loss under the model's most likely prediction
        return 1.0 - max_prob

    @staticmethod
    def margin(probabilities: Sequence[float]) -> float:
        r"""
        Computes the Margin uncertainty score (Settles Eq 2.2):
        x^*_M = \arg\min_x [P_\theta(\hat{y}_1|x) - P_\theta(\hat{y}_2|x)]
              = \arg\max_x [P_\theta(\hat{y}_2|x) - P_\theta(\hat{y}_1|x)]
        where \hat{y}_1 and \hat{y}_2 are the 1st and 2nd most likely predictions.

        We return the ambiguity metric: 1.0 - (P(\hat{y}_1) - P(\hat{y}_2)),
        so higher values represent smaller margins (higher ambiguity).

        Args:
            probabilities: Posterior probability distribution P(Y|x) over classes.

        Returns:
            Ambiguity score in [0, 1]. Higher indicates smaller margin between top two labels.
        """
        if len(probabilities) < 2:
            return 0.0
        # Sort probabilities in descending order
        sorted_probs = sorted(probabilities, reverse=True)
        margin_diff = sorted_probs[0] - sorted_probs[1]
        # Ambiguity is inverted so argmax selects smallest margin
        return 1.0 - margin_diff

    @staticmethod
    def entropy(probabilities: Sequence[float], base: float = 2.0) -> float:
        r"""
        Computes Shannon Entropy uncertainty (Settles Eq 2.3):
        x^*_H = \arg\max_x H_\theta(Y|x) = \arg\max_x \left( -\sum_y P_\theta(y|x) \log P_\theta(y|x) \right)

        Args:
            probabilities: Posterior probability distribution P(Y|x) over classes.
            base: Logarithm base (default 2.0 for bits).

        Returns:
            Shannon entropy in bits (or nats if base=e).
        """
        if not probabilities:
            return 0.0
        ent = 0.0
        log_base = math.log(base)
        for p in probabilities:
            if p > 1e-15:
                ent -= p * (math.log(p) / log_base)
        return max(0.0, ent)

    @classmethod
    def score_instance(
        cls,
        probabilities: Sequence[float],
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.ENTROPY,
    ) -> float:
        """Computes uncertainty score for an instance under the specified strategy."""
        strat = (
            strategy.value
            if isinstance(strategy, ActiveLearningStrategy)
            else str(strategy).lower()
        )
        if strat in ("entropy", "shannon_entropy", ActiveLearningStrategy.ENTROPY.value):
            return cls.entropy(probabilities)
        elif strat in ("margin", "margin_sampling", ActiveLearningStrategy.MARGIN.value):
            return cls.margin(probabilities)
        elif strat in ("least_confident", "lc", ActiveLearningStrategy.LEAST_CONFIDENT.value):
            return cls.least_confident(probabilities)
        else:
            raise ValueError(f"Unknown uncertainty sampling strategy: {strategy}")

    @classmethod
    def select_query(
        cls,
        candidate_probabilities: Sequence[Sequence[float]],
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.ENTROPY,
    ) -> int:
        """
        Selects the index of the most uncertain instance in the candidate pool.

        Args:
            candidate_probabilities: List of posterior distributions for all x in U.
            strategy: 'entropy', 'margin', or 'least_confident'.

        Returns:
            Index x* of the candidate with maximum uncertainty utility.
        """
        if not candidate_probabilities:
            raise ValueError("Candidate pool is empty.")
        best_idx = 0
        best_score = -float("inf")
        for idx, probs in enumerate(candidate_probabilities):
            score = cls.score_instance(probs, strategy=strategy)
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx


class UncertaintySampler(UncertaintySamplingQueryStrategy):
    r"""Backward-compatible alias for UncertaintySamplingQueryStrategy."""


class UncertaintySamplingQuery(UncertaintySamplingQueryStrategy):
    r"""
    Explicit alias and solver for Uncertainty Sampling Query strategy
    from Burr Settles (2012), Chapter 2.
    Provides least_confident (Eq 2.1), margin (Eq 2.2), and entropy (Eq 2.3).
    """


# ===========================================================================
# 2. Query By Committee (Settles 2012, Chapter 3)
# ===========================================================================


class QueryByCommitteeStrategy:
    """
    Implements Query by Committee (QBC) disagreement heuristics.
    Reference: Settles (2012), Section 3.4 'Query by Committee', Equations 3.1 - 3.3.
    """

    @staticmethod
    def hard_vote_entropy(committee_predictions: Sequence[int], num_classes: int) -> float:
        r"""
        Computes Hard Vote Entropy (Settles Eq 3.1):
        x^*_{VE} = \arg\max_x -\sum_y \frac{\text{vote}_\mathcal{C}(y, x)}{|C|} \log \frac{\text{vote}_\mathcal{C}(y, x)}{|C|}
        where vote_\mathcal{C}(y, x) is the count of hypotheses predicting label y.

        Args:
            committee_predictions: List of class labels predicted by each committee member.
            num_classes: Total number of discrete class labels.

        Returns:
            Vote entropy of the discrete predictions in bits.
        """
        c_size = len(committee_predictions)
        if c_size == 0:
            return 0.0

        votes = [0] * num_classes
        for pred in committee_predictions:
            if 0 <= pred < num_classes:
                votes[pred] += 1

        ent = 0.0
        for count in votes:
            if count > 0:
                p = count / c_size
                ent -= p * math.log2(p)
        return max(0.0, ent)

    @staticmethod
    def soft_vote_entropy(
        committee_posteriors: Sequence[Sequence[float]],
    ) -> float:
        r"""
        Computes Soft Vote Entropy (Consensus Entropy, Settles Eq 3.2):
        P_\mathcal{C}(y|x) = \frac{1}{|C|} \sum_{\theta \in \mathcal{C}} P_\theta(y|x)
        x^*_{SVE} = \arg\max_x -\sum_y P_\mathcal{C}(y|x) \log P_\mathcal{C}(y|x)

        Args:
            committee_posteriors: Matrix [C, K] of class probabilities from each committee member.

        Returns:
            Entropy of the consensus probability distribution in bits.
        """
        c_size = len(committee_posteriors)
        if c_size == 0:
            return 0.0
        num_classes = len(committee_posteriors[0])

        consensus = [0.0] * num_classes
        for member_probs in committee_posteriors:
            for k in range(num_classes):
                consensus[k] += member_probs[k] / c_size

        return UncertaintySamplingQueryStrategy.entropy(consensus)

    @staticmethod
    def kl_divergence_to_consensus(
        committee_posteriors: Sequence[Sequence[float]],
    ) -> float:
        r"""
        Computes Average Kullback-Leibler (KL) Divergence to Consensus (Settles Eq 3.3):
        x^*_{KL} = \arg\max_x \frac{1}{|C|} \sum_{\theta \in \mathcal{C}} D_{KL}(P_\theta(Y|x) \,\|\, P_\mathcal{C}(Y|x))
        where D_{KL}(P \,\|\, Q) = \sum_y P(y|x) \log \frac{P(y|x)}{Q(y|x)}.

        Args:
            committee_posteriors: Matrix [C, K] of class probabilities from each committee member.

        Returns:
            Average KL divergence quantifying disagreement.
        """
        c_size = len(committee_posteriors)
        if c_size == 0:
            return 0.0
        num_classes = len(committee_posteriors[0])

        # 1. Compute consensus distribution P_C
        consensus = [0.0] * num_classes
        for member_probs in committee_posteriors:
            for k in range(num_classes):
                consensus[k] += member_probs[k] / c_size

        # 2. Compute average KL divergence
        avg_kl = 0.0
        for member_probs in committee_posteriors:
            member_kl = 0.0
            for k in range(num_classes):
                p = member_probs[k]
                q = consensus[k]
                if p > 1e-15 and q > 1e-15:
                    member_kl += p * math.log2(p / q)
            avg_kl += member_kl / c_size

        return max(0.0, avg_kl)

    @staticmethod
    def jensen_shannon_divergence(
        committee_posteriors: Sequence[Sequence[float]],
        base: float = 2.0,
    ) -> float:
        r"""
        Computes the Jensen-Shannon Divergence (JSD) disagreement score (Melville et al., 2005):
        JSD(P_1, ..., P_C) = \frac{1}{|C|} \sum_{\theta \in \mathcal{C}} D_{KL}(P_\theta(Y|x) \,\|\, P_\mathcal{C}(Y|x))
        where P_\mathcal{C}(y|x) = \frac{1}{|C|} \sum_{\theta \in \mathcal{C}} P_\theta(y|x) is the consensus mixture.

        The Jensen-Shannon divergence is a symmetric and smoothed divergence measure bounded in [0, 1] (when base=2).
        Settles (2012), Section 3.4.

        Args:
            committee_posteriors: Matrix [C, K] of class probabilities from each committee member.
            base: Logarithm base (default 2.0 for bits).

        Returns:
            Jensen-Shannon divergence score quantifying committee disagreement.
        """
        c_size = len(committee_posteriors)
        if c_size == 0:
            return 0.0
        num_classes = len(committee_posteriors[0])

        consensus = [0.0] * num_classes
        for member_probs in committee_posteriors:
            for k in range(num_classes):
                consensus[k] += member_probs[k] / c_size

        log_base = math.log(base)
        jsd = 0.0
        for member_probs in committee_posteriors:
            member_kl = 0.0
            for k in range(num_classes):
                p = member_probs[k]
                q = consensus[k]
                if p > 1e-15 and q > 1e-15:
                    member_kl += p * (math.log(p / q) / log_base)
            jsd += member_kl / c_size

        return max(0.0, jsd)

    @staticmethod
    def regression_variance(committee_predictions: Sequence[float]) -> float:
        r"""
        Computes Output Variance for Regression QBC (Settles, Section 3.4, p. 31):
        \sigma^2_\mathcal{C}(x) = \frac{1}{|C|} \sum_{\theta \in \mathcal{C}} (\hat{y}_\theta(x) - \bar{y}_\mathcal{C}(x))^2

        Args:
            committee_predictions: Scalar regression predictions from each committee member.

        Returns:
            Sample variance across committee predictions.
        """
        c_size = len(committee_predictions)
        if c_size <= 1:
            return 0.0
        mean_pred = sum(committee_predictions) / c_size
        variance = sum((y - mean_pred) ** 2 for y in committee_predictions) / c_size
        return variance

    @classmethod
    def score_instance(
        cls,
        committee_posteriors: Sequence[Sequence[float]],
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.KL_DIVERGENCE,
    ) -> float:
        """Computes QBC disagreement score under the specified heuristic."""
        strat = (
            strategy.value
            if isinstance(strategy, ActiveLearningStrategy)
            else str(strategy).lower()
        )
        if strat in ("kl_divergence", "kl", ActiveLearningStrategy.KL_DIVERGENCE.value):
            return cls.kl_divergence_to_consensus(committee_posteriors)
        elif strat in (
            "jensen_shannon_divergence",
            "jsd",
            ActiveLearningStrategy.JENSEN_SHANNON_DIVERGENCE.value,
        ):
            return cls.jensen_shannon_divergence(committee_posteriors)
        elif strat in ("soft_vote_entropy", "sve", ActiveLearningStrategy.SOFT_VOTE_ENTROPY.value):
            return cls.soft_vote_entropy(committee_posteriors)
        elif strat in (
            "vote_entropy",
            "hard_vote_entropy",
            ActiveLearningStrategy.VOTE_ENTROPY.value,
        ):
            num_classes = len(committee_posteriors[0]) if committee_posteriors else 0
            votes = [max(range(len(cp)), key=lambda k: cp[k]) for cp in committee_posteriors]
            return cls.hard_vote_entropy(votes, num_classes=num_classes)
        else:
            raise ValueError(f"Unknown QBC strategy: {strategy}")

    @classmethod
    def select_query(
        cls,
        candidate_committee_posteriors: Sequence[Sequence[Sequence[float]]],
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.KL_DIVERGENCE,
    ) -> int:
        """
        Selects the index of the instance in the candidate pool maximizing committee disagreement.

        Args:
            candidate_committee_posteriors: List of [C, K] probability matrices for each candidate in U.
            strategy: 'kl_divergence', 'jensen_shannon_divergence', 'soft_vote_entropy', or 'vote_entropy'.

        Returns:
            Index x* of the candidate with maximum disagreement utility.
        """
        if not candidate_committee_posteriors:
            raise ValueError("Candidate pool is empty.")
        best_idx = 0
        best_score = -float("inf")
        for idx, posteriors in enumerate(candidate_committee_posteriors):
            score = cls.score_instance(posteriors, strategy=strategy)
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx


class QueryByCommittee(QueryByCommitteeStrategy):
    r"""Backward-compatible alias for QueryByCommitteeStrategy."""


# ===========================================================================
# 3. Expected Error Reduction (Settles 2012, Chapter 4)
# ===========================================================================


class ExpectedErrorReduction:
    """
    Implements Expected Error Reduction (EER) decision-theoretic framework.
    Reference: Settles (2012), Section 4.1 'Expected Error Reduction', Equations 4.1 - 4.3.
    """

    @staticmethod
    def expected_01_loss(
        candidate_p_y: Sequence[float],
        future_error_under_hypothetical_labels: Sequence[float],
    ) -> float:
        r"""
        Calculates the expected future 0/1-loss over the unlabeled pool U (Settles Eq 4.1):
        x^*_{0/1} = \arg\min_x \sum_y P_\theta(y|x) \left[ \sum_{x' \in \mathcal{U}} (1 - P_{\theta^{+\langle x,y \rangle}}(\hat{y}'|x')) \right]

        Args:
            candidate_p_y: Current model's posterior P_\theta(Y=y|x) for candidate x.
            future_error_under_hypothetical_labels: The total 0/1-loss over U after retraining
                with hypothetical label y, for each y \in {0, ..., K-1}.

        Returns:
            Expected future 0/1-loss across the pool.
        """
        expected_loss = 0.0
        for py, future_loss in zip(
            candidate_p_y, future_error_under_hypothetical_labels, strict=False
        ):
            expected_loss += py * future_loss
        return expected_loss

    @staticmethod
    def expected_log_loss(
        candidate_p_y: Sequence[float],
        future_entropy_under_hypothetical_labels: Sequence[float],
    ) -> float:
        r"""
        Calculates the expected future log-loss / entropy over the unlabeled pool U (Settles Eq 4.2 - 4.3):
        x^*_{LL} = \arg\min_x \sum_y P_\theta(y|x) \sum_{x' \in \mathcal{U}} H_{\theta^{+\langle x,y \rangle}}(Y|x')

        Args:
            candidate_p_y: Current model's posterior P_\theta(Y=y|x) for candidate x.
            future_entropy_under_hypothetical_labels: Total entropy sum over U after retraining
                with hypothetical label y, for each y.

        Returns:
            Expected future log-loss / entropy over the pool.
        """
        expected_logloss = 0.0
        for py, future_ent in zip(
            candidate_p_y, future_entropy_under_hypothetical_labels, strict=False
        ):
            expected_logloss += py * future_ent
        return expected_logloss


# ===========================================================================
# 4. Expected Model Change / Expected Gradient Length (Settles et al. 2008)
# ===========================================================================


class ExpectedModelChange:
    """
    Implements Expected Model Change and Expected Gradient Length (EGL).
    Reference: Settles, Craven & Ray (2008); Settles (2012) Section 4.2 & 6.1.
    """

    @staticmethod
    def expected_gradient_length_multinomial(
        features_x: Sequence[float],
        probabilities: Sequence[float],
    ) -> float:
        r"""
        Computes the Expected Gradient Length (EGL) for a multinomial logistic regression /
        softmax model with cross-entropy loss:
        x^*_{EGL} = \arg\max_x \sum_y P_\theta(y|x) \|\nabla_\theta \ell(\langle x, y \rangle; \theta)\|_2

        For softmax cross-entropy, \nabla_{\theta_k} \ell(\langle x, y \rangle) = (P(y=k|x) - \mathbf{1}\{y=k\}) \cdot x.
        The gradient norm for hypothetical label y is:
        \|\nabla_\theta \ell\|_2 = \|x\|_2 \cdot \sqrt{\sum_k (P(y=k|x) - \mathbf{1}\{y=k\})^2}.

        Args:
            features_x: Feature vector of candidate x.
            probabilities: Model posterior probabilities [P(y=0|x), ..., P(y=K-1|x)].

        Returns:
            Expected gradient length utility score.
        """
        x_norm = math.sqrt(sum(f * f for f in features_x))
        if x_norm < 1e-15:
            return 0.0

        num_classes = len(probabilities)
        egl = 0.0

        # Sum over each hypothetical true label y
        for y in range(num_classes):
            p_y = probabilities[y]
            # Norm of prediction error vector under label y: (P - e_y)
            sq_err_sum = 0.0
            for k in range(num_classes):
                indicator = 1.0 if k == y else 0.0
                diff = probabilities[k] - indicator
                sq_err_sum += diff * diff

            grad_norm = x_norm * math.sqrt(sq_err_sum)
            egl += p_y * grad_norm

        return egl

    @staticmethod
    def expected_parameter_displacement(
        probabilities: Sequence[float],
        hypothetical_displacements: Sequence[float],
    ) -> float:
        r"""
        Computes generic Expected Model Change via parameter displacement norm:
        x^*_{EMC} = \arg\max_x \sum_y P_\theta(y|x) \|\theta^{+\langle x,y \rangle} - \theta\|_2

        Args:
            probabilities: Model posterior P(Y=y|x).
            hypothetical_displacements: Euclidean norm of (\theta^{+\langle x,y \rangle} - \theta) for each y.

        Returns:
            Expected parameter displacement.
        """
        emc = 0.0
        for p, disp in zip(probabilities, hypothetical_displacements, strict=False):
            emc += p * disp
        return emc


# ===========================================================================
# 5. Epistemic Belief State (Powell B_t) under Censored Demand
# ===========================================================================


@dataclass
class ActiveLearningBeliefState(BeliefState):
    r"""
    Powell's Epistemic Belief State B_t for sequential active inquiry and demand estimation.
    Tracks labeled observations \mathcal{L}_t, unlabeled candidates \mathcal{U}_t,
    and parameter distributions under partial observability or censored demand.
    """

    # Labeled instances: list of (feature_vector, label)
    labeled_data: list[tuple[Sequence[float], int | float]] = field(default_factory=list)
    # Unlabeled pool U_t: list of feature vectors
    unlabeled_pool: list[Sequence[float]] = field(default_factory=list)
    # Current model parameters (weights or regression coefficients)
    model_weights: dict[str, Any] = field(default_factory=dict)
    # Censored feedback records: list of (decision_x, observed_y, is_censored)
    censored_history: list[tuple[float, float, bool]] = field(default_factory=list)
    # Epistemic uncertainty measure across the domain
    epistemic_entropy: float = 0.0
    # Discrete demand distribution posterior P(D=d_k)
    demand_probabilities: list[float] = field(default_factory=list)
    iteration: int = 0

    def record_query(
        self,
        features: Sequence[float],
        label: float,
        pool_index: int | None = None,
    ) -> ActiveLearningBeliefState:
        r"""
        Incorporates exogenous information W_{t+1} = (x^*, y^*) into Belief State:
        B_{t+1} = B^M(B_t, x_t, W_{t+1}). Returns an updated Belief State.
        """
        new_labeled = list(self.labeled_data)
        new_labeled.append((features, label))

        new_pool = list(self.unlabeled_pool)
        if pool_index is not None and 0 <= pool_index < len(new_pool):
            new_pool.pop(pool_index)

        return ActiveLearningBeliefState(
            labeled_data=new_labeled,
            unlabeled_pool=new_pool,
            model_weights=dict(self.model_weights),
            censored_history=list(self.censored_history),
            epistemic_entropy=self.epistemic_entropy,
            demand_probabilities=list(self.demand_probabilities),
            iteration=self.iteration + 1,
        )

    def record_censored_observation(
        self,
        decision_x: float,
        observed_y: float,
        is_censored: bool,
    ) -> ActiveLearningBeliefState:
        r"""
        Records stochastic inventory sales under partial observability:
        Y_{t+1} = \min(D_{t+1}, x_t).
        If Y_{t+1} == x_t, demand is right-censored (D_{t+1} >= x_t).
        """
        new_censored = list(self.censored_history)
        new_censored.append((decision_x, observed_y, is_censored))

        return ActiveLearningBeliefState(
            labeled_data=list(self.labeled_data),
            unlabeled_pool=list(self.unlabeled_pool),
            model_weights=dict(self.model_weights),
            censored_history=new_censored,
            epistemic_entropy=self.epistemic_entropy,
            demand_probabilities=list(self.demand_probabilities),
            iteration=self.iteration + 1,
        )


# ===========================================================================
# 6. Active Belief Updater and Censored Demand Solver
# ===========================================================================


class ActiveBeliefUpdater:
    r"""
    Solver for Epistemic Belief State B_t Updating under Censored Demand and Partial Observability.
    Bridges Burr Settles' active query heuristics into Warren Powell's sequential
    decision framework S_t = (R_t, I_t, B_t) -> x_t -> W_{t+1} -> S_{t+1}.

    Under censored demand:
    Setting stocking level x_t produces realized sales Y_{t+1} = \min(D_{t+1}, x_t).
    - If Y_{t+1} < x_t: true demand D_{t+1} is revealed (uncensored observation).
    - If Y_{t+1} == x_t: demand is right-censored (partial observability, D_{t+1} \ge x_t).

    Standard passive learners suffer from severe downward bias because stockout
    demand is truncated. ActiveBeliefUpdater uses formal Active Learning query strategies
    (Uncertainty Sampling, QBC, EGL, and EER) to select exploratory inventory and price probes
    that maximize information gain about the true demand distribution while balancing
    expected economic profit:
    x^*_t = \arg\max_{x \in \mathcal{X}} \left[ (1 - \lambda) \cdot \text{Norm}(\mathbb{E}[C(S_t, x)])
                                            + \lambda \cdot \text{Norm}(u_{\text{active}}(x)) \right].
    """

    def __init__(
        self,
        demand_classes: Sequence[float],
        prior_probabilities: Sequence[float] | None = None,
        exploration_weight: float = 0.25,
        observation_noise_sigma: float = 1.0,
    ):
        r"""
        Args:
            demand_classes: Discrete possible demand levels [d_1, d_2, ..., d_K].
            prior_probabilities: Initial prior P(D = d_k). If None, uniform prior is assumed.
            exploration_weight: \lambda \in [0, 1] balancing immediate reward vs active query utility.
            observation_noise_sigma: Noise standard deviation for uncensored observations.
        """
        self.demand_classes = list(demand_classes)
        self.num_classes = len(demand_classes)
        if prior_probabilities is not None:
            total_p = sum(prior_probabilities)
            self.posterior_probabilities = [p / total_p for p in prior_probabilities]
        else:
            self.posterior_probabilities = [1.0 / self.num_classes] * self.num_classes
        self.exploration_weight = exploration_weight
        self.observation_noise_sigma = observation_noise_sigma
        self.belief_state = ActiveLearningBeliefState(
            demand_probabilities=list(self.posterior_probabilities),
            epistemic_entropy=UncertaintySamplingQueryStrategy.entropy(
                self.posterior_probabilities
            ),
        )

    def update_belief_from_observation(
        self, stocking_level: float, observed_sales: float
    ) -> ActiveLearningBeliefState:
        r"""
        Performs Bayesian belief update under censored observation:
        - If observed_sales < stocking_level: exact observation D = observed_sales.
          Likelihood P(Y \mid D = d_k) \propto \exp\left(-\frac{(d_k - Y)^2}{2 \sigma^2}\right).
        - If observed_sales == stocking_level: right-censoring D >= stocking_level.
          Likelihood P(\text{censored} \mid D = d_k) = 1.0 if d_k \ge stocking_level else 0.05.
        """
        is_censored = bool(observed_sales >= stocking_level - 1e-6)
        new_probs = [0.0] * self.num_classes
        sigma_sq = max(1e-6, self.observation_noise_sigma**2)

        if not is_censored:
            # Bayesian update with Gaussian observation noise
            for k in range(self.num_classes):
                dist = self.demand_classes[k] - observed_sales
                likelihood = math.exp(-0.5 * (dist**2) / sigma_sq)
                new_probs[k] = self.posterior_probabilities[k] * likelihood
        else:
            # Right-censored: Likelihood P(censored | D = d_k) = 1 if d_k >= stocking_level else 0
            for k in range(self.num_classes):
                d_val = self.demand_classes[k]
                # Small probability of mismeasurement when below stocking level
                likelihood = 1.0 if d_val >= stocking_level - 1e-6 else 0.05
                new_probs[k] = self.posterior_probabilities[k] * likelihood

        total_mass = sum(new_probs)
        if total_mass > 1e-15:
            self.posterior_probabilities = [p / total_mass for p in new_probs]

        # Update belief state
        self.belief_state = self.belief_state.record_censored_observation(
            decision_x=stocking_level,
            observed_y=observed_sales,
            is_censored=is_censored,
        )
        self.belief_state.demand_probabilities = list(self.posterior_probabilities)
        self.belief_state.epistemic_entropy = UncertaintySamplingQueryStrategy.entropy(
            self.posterior_probabilities
        )
        return self.belief_state

    def compute_active_utility(
        self,
        candidate_stocking_level: float,
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.ENTROPY,
        committee_posteriors: Sequence[Sequence[float]] | None = None,
    ) -> float:
        r"""
        Evaluates the active learning query utility of testing a specific stocking level.

        Args:
            candidate_stocking_level: Proposed inventory decision x.
            strategy: Active learning heuristic to evaluate.
            committee_posteriors: Optional committee posterior distributions for QBC methods.

        Returns:
            Scalar informativeness score for candidate x.
        """
        # Formulate hypothetical distribution of realized sales Y given candidate x
        # Y = min(D, x)
        y_probs: dict[float, float] = {}
        for p, d in zip(self.posterior_probabilities, self.demand_classes, strict=False):
            realized_y = min(d, candidate_stocking_level)
            y_probs[realized_y] = y_probs.get(realized_y, 0.0) + p

        y_dist = list(y_probs.values())
        strat = (
            strategy.value
            if isinstance(strategy, ActiveLearningStrategy)
            else str(strategy).lower()
        )

        if strat in (ActiveLearningStrategy.LEAST_CONFIDENT.value, "least_confident", "lc"):
            return UncertaintySamplingQueryStrategy.least_confident(y_dist)
        elif strat in (ActiveLearningStrategy.MARGIN.value, "margin"):
            return UncertaintySamplingQueryStrategy.margin(y_dist)
        elif strat in (ActiveLearningStrategy.ENTROPY.value, "entropy", "shannon_entropy"):
            return UncertaintySamplingQueryStrategy.entropy(y_dist)
        elif strat in (ActiveLearningStrategy.VOTE_ENTROPY.value, "vote_entropy"):
            if committee_posteriors:
                votes = [max(range(len(cp)), key=lambda k: cp[k]) for cp in committee_posteriors]
                return QueryByCommitteeStrategy.hard_vote_entropy(votes, self.num_classes)
            return UncertaintySamplingQueryStrategy.entropy(y_dist)
        elif strat in (ActiveLearningStrategy.SOFT_VOTE_ENTROPY.value, "soft_vote_entropy"):
            if committee_posteriors:
                return QueryByCommitteeStrategy.soft_vote_entropy(committee_posteriors)
            return UncertaintySamplingQueryStrategy.entropy(y_dist)
        elif strat in (ActiveLearningStrategy.KL_DIVERGENCE.value, "kl_divergence", "kl"):
            if committee_posteriors:
                return QueryByCommitteeStrategy.kl_divergence_to_consensus(committee_posteriors)
            return UncertaintySamplingQueryStrategy.entropy(y_dist)
        elif strat in (
            ActiveLearningStrategy.JENSEN_SHANNON_DIVERGENCE.value,
            "jensen_shannon_divergence",
            "jsd",
        ):
            if committee_posteriors:
                return QueryByCommitteeStrategy.jensen_shannon_divergence(committee_posteriors)
            return UncertaintySamplingQueryStrategy.entropy(y_dist)
        elif strat in (
            ActiveLearningStrategy.EXPECTED_GRADIENT_LENGTH.value,
            "expected_gradient_length",
            "egl",
        ):
            feat = [1.0, float(candidate_stocking_level) / 100.0]
            return ExpectedModelChange.expected_gradient_length_multinomial(
                features_x=feat, probabilities=self.posterior_probabilities
            )
        else:
            return UncertaintySamplingQueryStrategy.entropy(y_dist)

    def expected_economic_profit(
        self,
        stocking_level: float,
        unit_price: float = 10.0,
        unit_cost: float = 4.0,
        holding_cost: float = 1.0,
        stockout_penalty: float = 2.0,
    ) -> float:
        r"""
        Computes expected financial contribution E[C(S_t, x_t)] under current belief B_t:
        Payoff = price * \min(D, x) - cost * x - holding * \max(0, x - D) - stockout * \max(0, D - x).
        """
        exp_profit = 0.0
        for p, d in zip(self.posterior_probabilities, self.demand_classes, strict=False):
            sales = min(d, stocking_level)
            leftover = max(0.0, stocking_level - d)
            unmet = max(0.0, d - stocking_level)
            revenue = unit_price * sales
            purchase_cost = unit_cost * stocking_level
            holding = holding_cost * leftover
            penalty = stockout_penalty * unmet
            profit = revenue - purchase_cost - holding - penalty
            exp_profit += p * profit
        return exp_profit

    def select_decision(
        self,
        candidate_levels: Sequence[float],
        strategy: str | ActiveLearningStrategy = ActiveLearningStrategy.ENTROPY,
        unit_price: float = 10.0,
        unit_cost: float = 4.0,
        holding_cost: float = 1.0,
        stockout_penalty: float = 2.0,
        committee_posteriors: Sequence[Sequence[float]] | None = None,
    ) -> tuple[float, dict[str, float]]:
        r"""
        Selects the optimal sequential decision x^*_t balancing expected economic return
        and epistemic active learning information utility:
        x^*_t = \arg\max_{x \in \mathcal{X}} \left[ (1 - \lambda) \cdot \frac{\text{Profit}(x)}{\text{Norm}}
                                                + \lambda \cdot \frac{\text{ActiveUtility}(x)}{\text{Norm}} \right]

        Args:
            candidate_levels: Available inventory / capacity choices.
            strategy: Active learning heuristic to resolve epistemic ambiguity.
            unit_price: Sales price per unit.
            unit_cost: Procurement cost per unit.
            holding_cost: Inventory holding cost per unsold unit.
            stockout_penalty: Penalty per unit of unmet demand.
            committee_posteriors: Optional committee posteriors for QBC.

        Returns:
            Tuple of (optimal_decision_x, diagnostics_dict).
        """
        if not candidate_levels:
            raise ValueError("Candidate stocking levels cannot be empty.")

        profits = [
            self.expected_economic_profit(
                x,
                unit_price=unit_price,
                unit_cost=unit_cost,
                holding_cost=holding_cost,
                stockout_penalty=stockout_penalty,
            )
            for x in candidate_levels
        ]
        utilities = [
            self.compute_active_utility(
                x, strategy=strategy, committee_posteriors=committee_posteriors
            )
            for x in candidate_levels
        ]

        min_p, max_p = min(profits), max(profits)
        range_p = max_p - min_p if max_p > min_p else 1.0

        min_u, max_u = min(utilities), max(utilities)
        range_u = max_u - min_u if max_u > min_u else 1.0

        lam = self.exploration_weight
        best_x = candidate_levels[0]
        best_combined = -float("inf")
        diagnostics: dict[str, float] = {}

        for x, p, u in zip(candidate_levels, profits, utilities, strict=False):
            norm_p = (p - min_p) / range_p
            norm_u = (u - min_u) / range_u
            combined_score = (1.0 - lam) * norm_p + lam * norm_u
            diagnostics[f"x={x}"] = combined_score
            if combined_score > best_combined:
                best_combined = combined_score
                best_x = x

        diagnostics["best_decision"] = best_x
        diagnostics["best_combined_score"] = best_combined
        return best_x, diagnostics


class CensoredDemandActiveLearner(ActiveBeliefUpdater):
    r"""
    Active Learning Solver for Censored Demand and Epistemic Policy Optimization.
    Bridges Burr Settles' active query heuristics into Warren Powell's sequential
    decision framework S_t = (R_t, I_t, B_t) -> x_t -> W_{t+1} -> S_{t+1}.
    Inherits directly from ActiveBeliefUpdater for full backward compatibility.
    """


__all__ = [
    "ActiveBeliefUpdater",
    "ActiveLearningBeliefState",
    "ActiveLearningStrategy",
    "CensoredDemandActiveLearner",
    "ExpectedErrorReduction",
    "ExpectedModelChange",
    "QueryByCommittee",
    "QueryByCommitteeStrategy",
    "UncertaintySampler",
    "UncertaintySamplingQuery",
    "UncertaintySamplingQueryStrategy",
]
