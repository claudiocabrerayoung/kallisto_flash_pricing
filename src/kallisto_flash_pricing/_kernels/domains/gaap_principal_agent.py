from dataclasses import dataclass


@dataclass
class TransactionContext:
    """
    (EY ASC 606 Guide - Section 4.4: Principal vs. Agent considerations)
    Context of a transaction in a marketplace or two-sided market.
    """

    gross_transaction_price: float
    supplier_cost: float
    bears_inventory_risk: bool
    has_pricing_discretion: bool
    primarily_responsible_for_fulfillment: bool


class PrincipalAgentEvaluator:
    """
    Evaluates whether an RL Marketplace Agent recognizes Gross Revenue (Principal)
    or Net Commission (Agent) based on ASC 606 Control indicators.
    """

    def evaluate_role(self, context: TransactionContext) -> str:
        """
        Determines the role of the entity based on control indicators.
        """
        # If the entity controls the specified good/service before transfer, it is a Principal.
        # Key indicators of control:
        indicators_met = sum(
            [
                context.bears_inventory_risk,
                context.has_pricing_discretion,
                context.primarily_responsible_for_fulfillment,
            ]
        )

        # In a strict GAAP interpretation, if we bear inventory risk or have broad pricing discretion + fulfillment,
        # we act as a principal. We use a threshold of 2 out of 3 indicators for algorithmic simplicity.
        if indicators_met >= 2 or context.bears_inventory_risk:
            return "PRINCIPAL"
        else:
            return "AGENT"

    def calculate_recognized_revenue(self, context: TransactionContext) -> float:
        """
        Calculates the GAAP-compliant recognizable revenue for the Objective Function.
        """
        role = self.evaluate_role(context)

        if role == "PRINCIPAL":
            # Recognizes the Gross Transaction Price as Revenue.
            # (Note: Supplier cost will hit the income statement separately as COGS / Expense).
            return context.gross_transaction_price
        else:
            # Recognizes ONLY the Net Commission as Revenue.
            net_commission = context.gross_transaction_price - context.supplier_cost
            return net_commission
