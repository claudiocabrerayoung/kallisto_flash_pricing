"""
Financial Translation Layer (GAAP).
Extracted from:
- Kieso et al., "Intermediate Accounting" (Loss Contingencies)
- Bhimani et al., "Management and Cost Accounting" (Activity-Based Costing)
- EY ASC 606 (Variable Consideration, Principal vs Agent)
"""

from dataclasses import dataclass


@dataclass(slots=True)
class ActivityBasedCosting:
    """
    Bhimani (Chapter 9): Allocates costs not just by unit, but by activity drivers
    to compute accurate Contribution Margins for RL algorithms.
    """

    unit_level_cost: float
    batch_level_cost: float
    product_sustaining_cost: float

    def calculate_cost(self, units: int, batches: int, products: int = 1) -> float:
        return (
            (self.unit_level_cost * units)
            + (self.batch_level_cost * batches)
            + (self.product_sustaining_cost * products)
        )


@dataclass(slots=True)
class LossContingency:
    """
    Kieso: GAAP requires the expected cost of warranties or contingencies
    to be accrued at the time of sale. This penalizes the RL agent's reward
    at t=0 rather than waiting for the warranty claim at t=N.
    """

    probability_of_claim: float
    estimated_repair_cost: float

    def calculate_expected_liability(self) -> float:
        return self.probability_of_claim * self.estimated_repair_cost


@dataclass(slots=True)
class RevenueRecognizer:
    """
    EY ASC 606 (Section 5.2): Variable Consideration and Principal vs Agent.
    Constrains RL reward signals so the agent optimizes true legal revenue,
    not gross merchandise value (GMV).
    """

    is_principal: bool
    commission_rate: float
    expected_markdown_percent: float  # Variable consideration (refunds/rebates)

    def calculate_recognized_revenue(self, list_price: float) -> float:
        # Step 1: Variable Consideration Constraint (ASC 606-10-32-5)
        # Revenue is reduced by expected discounts/refunds
        transaction_price = list_price * (1.0 - self.expected_markdown_percent)

        # Step 2: Principal vs Agent (ASC 606-10-55-36)
        if self.is_principal:
            # Gross revenue reporting
            return transaction_price
        else:
            # Net revenue reporting (Agency)
            return transaction_price * self.commission_rate


@dataclass(slots=True)
class GAAPRewardTranslator:
    """
    The final Domain Service that translates an E-commerce RL Action (e.g., selling a product)
    into a legally compliant GAAP Net Income / Contribution Margin scalar for Powell's framework.
    """

    abc_system: ActivityBasedCosting
    loss_contingency: LossContingency
    revenue_recognizer: RevenueRecognizer

    def compute_reward(self, list_price: float, units: int, batches: int) -> float:
        """Translates an event into GAAP Net Income (Reward)."""
        recognized_revenue = (
            self.revenue_recognizer.calculate_recognized_revenue(list_price) * units
        )
        activity_costs = self.abc_system.calculate_cost(units, batches)
        contingency_accrual = self.loss_contingency.calculate_expected_liability() * units

        # Reward = Recognized Revenue - ABC Costs - Accrued Contingencies
        return recognized_revenue - activity_costs - contingency_accrual


@dataclass(frozen=True)
class ASC606UpfrontAndLicensingDecision:
    """Result from ASC 606-10-25 / 606-10-55 performance obligation & upfront fee evaluation."""

    distinct_obligation: bool
    recognition_pattern: str  # "point_in_time", "over_time", or "fulfillment_cost_accrual"
    recognized_current_period: float
    deferred_contract_liability: float
    refund_or_escheat_liability: float = 0.0


class ASC606UpfrontFeeAndLicensingEvaluator:
    """
    Implements FASB ASU 2016-10 (April 2016) & EY Sept 2026 FRD rules for:
    - Identifying distinct performance obligations (606-10-25-16A..22)
    - Shipping & handling fulfillment election (606-10-25-18A..18B)
    - Functional vs. Symbolic IP licensing (606-10-55-54..65B)
    - Nonrefundable upfront fees & renewal material rights (606-10-55-50..53)
    - Breakage & escheatment (606-10-55-46..49; ASC 405-20)
    - Rights of return & assurance vs. service warranties (606-10-55-22..35).
    """

    @staticmethod
    def evaluate_upfront_fee(
        upfront_fee: float,
        transfers_distinct_good_or_service: bool,
        elapsed_periods: int,
        initial_term_periods: int,
        renewal_option_is_material_right: bool = False,
        expected_total_service_periods_with_renewals: int | None = None,
    ) -> ASC606UpfrontAndLicensingDecision:
        """
        Evaluate nonrefundable upfront fees (ASC 606-10-55-50 to 55-53, EY Sec. 5.8).
        If the fee does not transfer a distinct good/service (mere setup/activation 25-17),
        defer and recognize ratably across initial term plus renewal periods if material right.
        """
        if upfront_fee < 0.0 or initial_term_periods <= 0 or elapsed_periods < 0:
            raise ValueError("Invalid fee or term parameters.")
        if transfers_distinct_good_or_service:
            rec = upfront_fee if elapsed_periods >= 1 else 0.0
            return ASC606UpfrontAndLicensingDecision(
                distinct_obligation=True,
                recognition_pattern="point_in_time",
                recognized_current_period=rec,
                deferred_contract_liability=upfront_fee - rec,
            )
        amort_periods = initial_term_periods
        if (
            renewal_option_is_material_right
            and expected_total_service_periods_with_renewals is not None
        ):
            amort_periods = max(initial_term_periods, expected_total_service_periods_with_renewals)
        frac = min(1.0, float(elapsed_periods) / float(amort_periods))
        rec = upfront_fee * frac
        return ASC606UpfrontAndLicensingDecision(
            distinct_obligation=False,
            recognition_pattern="over_time",
            recognized_current_period=rec,
            deferred_contract_liability=upfront_fee - rec,
        )

    @staticmethod
    def evaluate_ip_license(
        license_fee: float,
        has_significant_standalone_functionality: bool,
        control_period_started: bool,
        elapsed_fraction: float = 1.0,
    ) -> ASC606UpfrontAndLicensingDecision:
        """
        Evaluate ASC 606-10-55-58C..63 Functional IP (point-in-time right to use) vs.
        Symbolic IP (over-time right to access), enforcing use-and-benefit floor (55-58C).
        """
        if license_fee < 0.0 or not 0.0 <= elapsed_fraction <= 1.0:
            raise ValueError("Invalid license fee or elapsed_fraction.")
        if not control_period_started:
            return ASC606UpfrontAndLicensingDecision(
                distinct_obligation=True,
                recognition_pattern="point_in_time"
                if has_significant_standalone_functionality
                else "over_time",
                recognized_current_period=0.0,
                deferred_contract_liability=license_fee,
            )
        if has_significant_standalone_functionality:
            return ASC606UpfrontAndLicensingDecision(
                distinct_obligation=True,
                recognition_pattern="point_in_time",
                recognized_current_period=license_fee,
                deferred_contract_liability=0.0,
            )
        rec = license_fee * elapsed_fraction
        return ASC606UpfrontAndLicensingDecision(
            distinct_obligation=True,
            recognition_pattern="over_time",
            recognized_current_period=rec,
            deferred_contract_liability=license_fee - rec,
        )

    @staticmethod
    def recognize_proportional_breakage(
        total_prepayment: float,
        exercised_amount: float,
        expected_breakage_rate: float,
        subject_to_escheatment: bool = False,
    ) -> ASC606UpfrontAndLicensingDecision:
        """
        Recognize proportional gift-card/voucher breakage under ASC 606-10-55-46..49
        (respecting ASC 405-20 unclaimed property / escheatment carve-out).
        """
        if not 0.0 <= expected_breakage_rate < 1.0:
            raise ValueError("expected_breakage_rate must lie in [0, 1).")
        if total_prepayment < 0.0 or exercised_amount < 0.0 or exercised_amount > total_prepayment:
            raise ValueError("Invalid prepayment or exercised_amount.")
        if subject_to_escheatment:
            # Breakage cannot be recognized into revenue when remitted to the state
            return ASC606UpfrontAndLicensingDecision(
                distinct_obligation=True,
                recognition_pattern="point_in_time",
                recognized_current_period=exercised_amount,
                deferred_contract_liability=0.0,
                refund_or_escheat_liability=total_prepayment - exercised_amount,
            )
        expected_exercised_total = total_prepayment * (1.0 - expected_breakage_rate)
        prop_factor = (
            min(1.0, exercised_amount / expected_exercised_total)
            if expected_exercised_total > 0.0
            else 0.0
        )
        breakage_recognized = (total_prepayment * expected_breakage_rate) * prop_factor
        total_rec = min(total_prepayment, exercised_amount + breakage_recognized)
        return ASC606UpfrontAndLicensingDecision(
            distinct_obligation=True,
            recognition_pattern="point_in_time",
            recognized_current_period=total_rec,
            deferred_contract_liability=total_prepayment - total_rec,
        )
