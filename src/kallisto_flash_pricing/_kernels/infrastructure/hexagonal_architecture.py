from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T_Command = TypeVar("T_Command")
T_Response = TypeVar("T_Response")


class ApplicationService(ABC, Generic[T_Command, T_Response]):
    """
    The Port boundary of the Hexagon.
    Application Services orchestrate use cases. They do not contain business/mathematical logic.
    Instead, they:
    1. Receive a Command from a Driving Adapter.
    2. Fetch the required Aggregate from a Driven Adapter (Repository).
    3. Delegate the mathematical/business decision to the Aggregate (Powell's TransitionModel).
    4. Save the Aggregate.
    5. Return a Response.
    (Vernon, 2015 - Hexagonal Architecture / Ports & Adapters)
    """

    @abstractmethod
    def execute(self, command: T_Command) -> T_Response:
        pass


class DrivingAdapter:
    """
    Outside the Hexagon (Primary Adapter).
    Initiates interaction with the application. Examples: FastAPI HTTP Routers, CLI commands,
    Message Queue Consumers. It translates external requests into a Command and passes it
    to the ApplicationService.
    """


class DrivenAdapter:
    """
    Outside the Hexagon (Secondary Adapter).
    Implements the interfaces defined by the Domain or Application layers.
    Examples: SQLAlchemy Repositories, Kafka Event Publishers, external API clients.
    The Domain knows nothing about these implementations.
    """


class DomainLayer:
    """
    (Evans, 2014) The heart of business software. Responsible for representing concepts
    of the business, information about the business situation, and business rules.
    State that reflects the business situation is controlled and used here.
    Must be absolutely isolated from Infrastructure and Application layers.
    """


class DomainService(DomainLayer):
    """
    (Evans, 2014) An operation offered as an interface that stands alone in the model,
    without encapsulating state, as inherent to the domain.
    Used when a mathematical or business process cannot be naturally assigned to an Entity or Value Object.
    """
