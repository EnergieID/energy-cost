from . import be, nl
from .models import ConnectionType, CustomerType, RegionalData, Supplier

registry = {**be.registry, **nl.registry}

__all__ = ["RegionalData", "CustomerType", "ConnectionType", "Supplier", "be", "nl", "registry"]
