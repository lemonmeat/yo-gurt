"""The cups Survey has found so far, kept up to date one picture at a time.

Each picture the sweep stops for gives sightings: (the pan that would centre the cup, its bearing from the picture's
centre, how far out it stands or None). A sighting goes to the cup already on the map nearest it (within match_deg),
or else starts a new one, so cups found in earlier pictures keep their tag while the arm turns on and new ones are
added as they come into view: all of them need not be in one picture. Two boxes in one picture are always two cups.
A cup's pan is the average of its sightings, weighted towards those near the picture's centre, where the wide lens
gives the bearing right."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Cup:
    sightings: list[tuple[float, float]] = field(default_factory=list)   # (pan, weight)
    reaches: list[float] = field(default_factory=list)
    pictures: set[int] = field(default_factory=set)                      # which pictures saw it

    @property
    def pan(self) -> float:
        pans, weights = zip(*self.sightings, strict=True)
        return float(np.average(pans, weights=weights))

    @property
    def evidence(self) -> float:
        """How sure: the sightings' weights added up."""
        return sum(w for _, w in self.sightings)

    @property
    def reach(self) -> float | None:
        return float(np.median(self.reaches)) if self.reaches else None


def weight(bearing: float) -> float:
    """How much a sighting counts: 1 at the picture's centre, 1/2 at 15°, 1/5 at 30°, 1/10 at 45°."""
    return 1.0 / (1.0 + (bearing / 15.0) ** 2)


class CupMap:
    def __init__(self, match_deg: float, same_cup_deg: float):
        self.match_deg, self.same_cup_deg = match_deg, same_cup_deg
        self.cups: list[Cup] = []
        self.pictures = 0

    def add(self, sightings: list[tuple[float, float, float | None]]) -> None:
        """One picture's sightings: (pan, bearing, reach or None)."""
        picture, self.pictures = self.pictures, self.pictures + 1
        pairs = sorted((abs(cup.pan - pan), i, j) for i, cup in enumerate(self.cups)
                       for j, (pan, _, _) in enumerate(sightings))
        taken_cups, cup_for = set(), {}
        for gap, i, j in pairs:   # nearest first; each cup takes at most one box of a picture
            if gap <= self.match_deg and i not in taken_cups and j not in cup_for:
                taken_cups.add(i)
                cup_for[j] = self.cups[i]
        for j, (pan, bearing, reach) in enumerate(sightings):
            cup = cup_for.get(j)
            if cup is None:
                cup = Cup()
                self.cups.append(cup)
            cup.sightings.append((pan, weight(bearing)))
            cup.pictures.add(picture)
            if reach is not None:
                cup.reaches.append(reach)
        self._merge()

    def _merge(self) -> None:
        """One cup counted twice (its first sighting far out in the picture, where the bearing is off): two entries
        this close that no picture saw together are one cup."""
        merged = True
        while merged:
            merged = False
            for a in range(len(self.cups)):
                for b in range(a + 1, len(self.cups)):
                    one, two = self.cups[a], self.cups[b]
                    if abs(one.pan - two.pan) <= self.same_cup_deg and not one.pictures & two.pictures:
                        one.sightings += two.sightings
                        one.reaches += two.reaches
                        one.pictures |= two.pictures
                        del self.cups[b]
                        merged = True
                        break
                if merged:
                    break

    def found(self, min_sightings: int = 1) -> list[Cup]:
        """The cups seen in at least min_sightings pictures, by pan."""
        return sorted((cup for cup in self.cups if len(cup.pictures) >= min_sightings), key=lambda cup: cup.pan)
