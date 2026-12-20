# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lifetime tokens shared by native CPU and device-backed accepted equations."""

import weakref
from dataclasses import dataclass


@dataclass(frozen=True)
class _RetainedStateOwner:
    """Shared lifetime owner for one immutable accepted-state identifier."""

    _session: object
    _identifier: str

    def __init__(self, *, session, identifier):
        object.__setattr__(self, "_session", weakref.ref(session))
        object.__setattr__(self, "_identifier", str(identifier))

    def __del__(self):
        session = self._session()
        if session is not None:
            getattr(session, "_accepted_equations", {}).pop(self._identifier, None)


class RetainedStateToken(dict):
    """Opaque public token whose lifetime owns one session snapshot."""

    def __init__(self, *, session=None, identifier=None, dt=None, owner=None):
        if owner is None:
            owner = _RetainedStateOwner(session=session, identifier=identifier)
        identifier = owner._identifier
        super().__init__(identifier=identifier, dt=dt)
        self._owner = owner

    def __copy__(self):
        """A shallow diagnostic copy shares ownership of the retained state."""
        return type(self)(owner=self._owner, dt=self.get("dt"))

    def __deepcopy__(self, memo):
        """Diagnostic copies verify the live original without acquiring ownership."""
        return dict(self)


def retained_state_identifier(*, token):
    """Return the private immutable identifier carried by an accepted token."""
    if isinstance(token, RetainedStateToken):
        return token._owner._identifier
    return token.get("identifier") if isinstance(token, dict) else None


class RetainedStateIdentifier(str):
    """String-compatible identifier owning one model-side source snapshot."""

    def __new__(cls, value, *, owner, attribute):
        instance = super().__new__(cls, value)
        instance._owner = weakref.ref(owner)
        instance._attribute = attribute
        return instance

    def __deepcopy__(self, memo):
        return self

    def __del__(self):
        owner = self._owner()
        if owner is not None:
            getattr(owner, self._attribute, {}).pop(str(self), None)
