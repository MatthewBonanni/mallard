"""Simulation campaigns: one base case run at many points of a parameter space, declared in a campaign file
(docs/guide/campaigns.md). `python -m mallard.campaign --help` lists the commands."""
from . import continuation, launchers, qoi, refine, runner
from .points import Point, materialize, plan
from .spec import Campaign, CampaignError, load

__all__ = ["Campaign", "CampaignError", "Point", "load", "materialize", "plan"]
