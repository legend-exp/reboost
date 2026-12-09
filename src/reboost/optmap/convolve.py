from __future__ import annotations

import logging
from typing import Any, Literal, NamedTuple, TypeAlias

import awkward as ak
import lh5
import numpy as np
import pint
import pygeomoptics.scintillate as sc
from lgdo.types import Histogram
from numba import njit
from numpy.typing import NDArray
from pygeomoptics import fibers, lar, pen

log = logging.getLogger(__name__)


OPTMAP_ANY_CH = -1


class OptmapForConvolve(NamedTuple):
    """A loaded optmap for convolving."""

    dets: NDArray
    detidx: NDArray
    edges: tuple
    weights: NDArray


def open_optmap(optmap_fn: str) -> OptmapForConvolve:
    dets = lh5.ls(optmap_fn, "/channels/")
    detidx = np.arange(0, len(dets))

    optmap_all = lh5.read("/all/prob", optmap_fn)
    assert isinstance(optmap_all, Histogram)
    optmap_edges = tuple([b.edges for b in optmap_all.binning])

    ow = np.empty((detidx.shape[0] + 2, *optmap_all.weights.nda.shape), dtype=np.float64)
    # 0, ..., len(detidx)-1 AND OPTMAP_ANY_CH might be negative.
    ow[OPTMAP_ANY_CH] = optmap_all.weights.nda
    for i, nt in zip(detidx, dets, strict=True):
        optmap = lh5.read(f"/{nt}/prob", optmap_fn)
        assert isinstance(optmap, Histogram)
        ow[i] = optmap.weights.nda

    # if we have any individual channels registered, the sum is potentially larger than the
    # probability to find _any_ hit.
    if len(detidx) != 0:
        map_sum = np.sum(ow[0:-2], axis=0, where=(ow[0:-2] >= 0))
        assert not np.any(map_sum < 0)

        # give this check some numerical slack.
        if np.any(
            np.abs(map_sum[ow[OPTMAP_ANY_CH] >= 0] - ow[OPTMAP_ANY_CH][ow[OPTMAP_ANY_CH] >= 0])
            < -1e-15
        ):
            msg = "optical map does not fulfill relation sum(p_i) >= p_any"
            raise ValueError(msg)
    else:
        detidx = np.array([OPTMAP_ANY_CH])
        dets = ["all"]

    # check the exponent from the optical map file
    if "_hitcounts_exp" in lh5.ls(optmap_fn):
        msg = "found _hitcounts_exp which is not supported any more"
        raise RuntimeError(msg)

    dets = np.array([d.replace("/channels/", "") for d in dets])

    return OptmapForConvolve(dets, detidx, optmap_edges, ow)


def open_optmap_single(optmap_fn: str, spm_det: str) -> OptmapForConvolve:
    # check the exponent from the optical map file
    if "_hitcounts_exp" in lh5.ls(optmap_fn):
        msg = "found _hitcounts_exp which is not supported any more"
        raise RuntimeError(msg)

    h5_path = f"channels/{spm_det}" if spm_det != "all" else spm_det
    optmap = lh5.read(f"/{h5_path}/prob", optmap_fn)
    assert isinstance(optmap, Histogram)
    ow = np.empty((1, *optmap.weights.nda.shape), dtype=np.float64)
    ow[0] = optmap.weights.nda
    optmap_edges = tuple([b.edges for b in optmap.binning])

    return OptmapForConvolve(np.array([spm_det]), np.array([0]), optmap_edges, ow)


class NumdetStats(NamedTuple):
    """Statistics about the result of applying an optical map."""

    steps_looped: int = 0
    """total number of handled steps."""
    steps_oob: int = 0
    """energy deposition steps outside maps bounds."""
    steps_no_stats: int = 0
    """energy deposition steps in voxels without stats."""
    steps_zero: int = 0
    """energy deposition steps in voxels with zero detection probability."""

    energy_looped: float = 0
    """cumulative energy deposition handled."""
    energy_oob: float = 0
    """cumulative energy deposition outside maps bounds."""
    energy_no_stats: float = 0
    """cumulative energy deposition in voxels without stats."""
    energy_zero: float = 0
    """cumulative energy deposition  in voxels with zero detection probability."""

    vuv_primary_looped: int = 0
    """total number of handled VUV primaries."""
    vuv_primary_oob: int = 0
    """VUV primaries in voxels outside optmap domain."""
    vuv_primary_no_stats: int = 0
    """VUV primaries in voxels without optmap stats."""
    vuv_primary_zero: int = 0
    """VUV primaries in voxels with zero detection probability."""

    def warn(self: NumdetStats, *, warning_threshold_pct: float = 1.0) -> None:
        """Emit warnings when the current instance contains concerning results."""

        def _log(fmt: str, num: float, dem: float) -> None:
            pct = (num / dem) * 100 if dem > 0 else 0.0
            log.log(
                logging.WARNING if pct > warning_threshold_pct else logging.DEBUG,
                fmt + ": %d (%.2f%%)",  # noqa: G003
                num,
                pct,
            )

        _log("steps in optmap voxels without stats", self.steps_no_stats, self.steps_looped)
        _log("steps in optmap voxels with zero probability", self.steps_zero, self.steps_looped)
        _log("steps outside optmap domain", self.steps_oob, self.steps_looped)

        _log(
            "VUV_primary in voxels outside optmap domain",
            self.vuv_primary_oob,
            self.vuv_primary_looped,
        )
        _log(
            "VUV_primary in voxels with zero probability",
            self.vuv_primary_zero,
            self.vuv_primary_looped,
        )
        _log(
            "VUV_primary in voxels without optmap stats",
            self.vuv_primary_no_stats,
            self.vuv_primary_looped,
        )

    def __add__(self, other):
        assert isinstance(other, NumdetStats)
        self_dict = self._asdict()
        other_dict = other._asdict()
        new_dict = {k: self_dict[k] + other_dict[k] for k in self_dict}
        return NumdetStats(**new_dict)


def iterate_stepwise_depositions_scintillate(
    edep_hits: ak.Array,
    scint_mat_params: sc.ComputedScintParams,
    rng: np.random.Generator | None = None,
    mode: str = "no-fano",
):
    if edep_hits.particle.ndim == 1:
        msg = "the pe processors only support already reshaped output"
        raise ValueError(msg)

    rng = np.random.default_rng() if rng is None else rng
    counts = ak.num(edep_hits.edep)
    output_array = _iterate_stepwise_depositions_scintillate(
        edep_hits, rng, scint_mat_params, mode, ak.sum(counts)
    )

    return ak.unflatten(output_array, counts)


def iterate_stepwise_depositions_numdet(
    edep_hits: ak.Array,
    optmap: OptmapForConvolve,
    det: str,
    edep_for_stats: ak.Array | None = None,
    map_scaling: float = 1,
    map_scaling_sigma: float = 0,
    max_pes_per_hit: int = -1,
    rng: np.random.Generator | None = None,
    return_pes_expectation_value: bool = False,
    return_stats: bool = False,
    pes_expectation_masks: list[ak.Array] | None = None,
) -> (
    ak.Array
    | tuple[ak.Array, NDArray]
    | tuple[ak.Array, NDArray, NumdetStats]
    | tuple[ak.Array, NumdetStats]
):
    if edep_hits.xloc.ndim == 1:
        msg = "the pe processors only support already reshaped output"
        raise ValueError(msg)

    rng = np.random.default_rng() if rng is None else rng
    counts = ak.num(edep_hits.num_scint_ph)
    if pes_expectation_masks is not None and not return_pes_expectation_value:
        msg = "pes_expectation_masks needs return_pes_expectation_value"
        raise ValueError(msg)
    # one row of flat step flags per mask
    masks = np.zeros((len(pes_expectation_masks or []), ak.sum(counts)), dtype=np.bool_)
    for i, m in enumerate(pes_expectation_masks or []):
        masks[i] = ak.to_numpy(ak.flatten(m))
    output_array, exp_pes_array, exp_pes_masks, max_ph_reached, res, res2 = (
        _iterate_stepwise_depositions_numdet(
            edep_hits,
            edep_for_stats,
            rng,
            np.where(optmap.dets == det)[0][0],
            map_scaling,
            map_scaling_sigma,
            optmap.edges,
            optmap.weights,
            ak.sum(counts),
            masks,
            max_pes_per_hit,
            return_pes_expectation_value,
        )
    )

    stats = NumdetStats(**res, **res2)
    if not return_stats:
        stats.warn()

    return_val: tuple[Any, ...] = ()

    out = ak.unflatten(output_array, counts)
    if return_pes_expectation_value:
        return_val = (
            (out, max_ph_reached, exp_pes_array) if max_pes_per_hit > 0 else (out, exp_pes_array)
        )
        if pes_expectation_masks is not None:
            return_val = (*return_val, exp_pes_masks)
    elif max_pes_per_hit > 0:
        return_val = (out, max_ph_reached)
    else:
        return_val = (out,)

    if return_stats:
        return *return_val, stats
    return return_val if len(return_val) > 1 else return_val[0]


def iterate_stepwise_depositions_times(
    edep_hits: ak.Array,
    scint_mat_params: sc.ComputedScintParams,
    rng: np.random.Generator | None = None,
):
    if edep_hits.particle.ndim == 1:
        msg = "the pe processors only support already reshaped output"
        raise ValueError(msg)

    rng = np.random.default_rng() if rng is None else rng
    counts = ak.sum(edep_hits.num_det_ph, axis=1)
    output_array = _iterate_stepwise_depositions_times(
        edep_hits, rng, scint_mat_params, ak.sum(counts)
    )

    return ak.unflatten(output_array, counts)


@njit
def _pdgid_to_particle(pdgid: int) -> sc.ParticleIndex:
    """Map a PDG ID to the particle type used for the scintillation yield."""
    abs_pdgid = abs(pdgid)
    if abs_pdgid == 1000020040:
        return sc.PARTICLE_INDEX_ALPHA
    if abs_pdgid == 1000010020:
        return sc.PARTICLE_INDEX_DEUTERON
    if abs_pdgid == 1000010030:
        return sc.PARTICLE_INDEX_TRITON
    # protons, neutrons and nuclei, coded as 10LZZZAAAI (Z protons, A nucleons)
    if abs_pdgid in (2112, 2212) or (
        abs_pdgid // 10**9 % 10 == 1
        and abs_pdgid // 10**8 % 10 == 0
        and abs_pdgid // 10 % 1000 >= abs_pdgid // 10**4 % 1000
    ):
        return sc.PARTICLE_INDEX_ION
    return sc.PARTICLE_INDEX_ELECTRON


# - run with NUMBA_FULL_TRACEBACKS=1 NUMBA_BOUNDSCHECK=1 for testing/checking
# - cache=True does not work with outer prange, i.e. loading the cached file fails (numba bug?)
@njit(parallel=False, nogil=True, cache=True)
def _iterate_stepwise_depositions_scintillate(
    edep_hits, rng, scint_mat_params: sc.ComputedScintParams, mode: str, output_length: int
):
    pdgid_map = {}
    output = np.empty(shape=output_length, dtype=np.int64)

    output_index = 0
    for rowid in range(len(edep_hits)):  # iterate hits
        hit = edep_hits[rowid]
        for si in range(len(hit.particle)):  # iterate steps inside the hit
            # get the particle information.
            particle = hit.particle[si]
            if particle not in pdgid_map:
                pdgid_map[particle] = _pdgid_to_particle(particle)
            part = pdgid_map[particle]

            # do the scintillation.
            num_phot = sc.scintillate_numphot(
                scint_mat_params,
                part,
                hit.edep[si],
                rng,
                emission_term_model=("poisson" if mode == "no-fano" else "normal_fano"),
            )
            output[output_index] = num_phot
            output_index += 1

    assert output_index == output_length
    return output


# - run with NUMBA_FULL_TRACEBACKS=1 NUMBA_BOUNDSCHECK=1 for testing/checking
# - cache=True does not work with outer prange, i.e. loading the cached file fails (numba bug?)
@njit(parallel=False, nogil=True, cache=True)
def _iterate_stepwise_depositions_numdet(
    edep_hits,
    extra_edep_hits,
    rng,
    detidx: int,
    map_scaling: float,
    map_scaling_sigma: float,
    optmap_edges,
    optmap_weights,
    output_length: int,
    expectation_masks: NDArray[np.bool_],
    max_pes_per_hit: int = -1,
    return_pes_expectation_value: bool = False,
):
    steps_oob = steps_ib = steps_zero = steps_no_stats = 0
    energy_oob = energy_ib = energy_zero = energy_no_stats = 0.0
    vuv_primary_oob = vuv_primary_no_stats = vuv_primary_zero = vuv_primary_inb = 0
    output = np.empty(shape=output_length, dtype=np.int64)
    # p.e. expectation per row, at unit efficiency and before truncation
    expected_pes = np.empty(
        shape=len(edep_hits) if return_pes_expectation_value else 0, dtype=np.float64
    )
    # the same, from the steps flagged in each mask
    n_masks = expectation_masks.shape[0]
    expected_pes_masks = np.zeros(
        shape=(n_masks, len(edep_hits) if return_pes_expectation_value else 0), dtype=np.float64
    )
    has_max_ph_hit = np.full(shape=len(edep_hits), fill_value=False, dtype=np.bool)

    output_index = 0
    for rowid in range(len(edep_hits)):  # iterate hits
        hit = edep_hits[rowid]

        map_scaling_evt = map_scaling
        if map_scaling_sigma > 0:
            map_scaling_evt = rng.normal(loc=map_scaling, scale=map_scaling_sigma)

        # iterate steps inside the hit
        photons_in_hit = 0
        expected_pes_row = 0.0
        for si in range(len(hit.xloc)):
            capped = max_pes_per_hit > 0 and photons_in_hit >= max_pes_per_hit
            if capped and not return_pes_expectation_value:
                output[output_index] = 0
                output_index += 1
                has_max_ph_hit[rowid] = True
                continue

            vuv_step = hit.num_scint_ph[si]
            edep = 0.0
            if extra_edep_hits is not None:
                edep = extra_edep_hits[rowid][si]

            loc = np.array([hit.xloc[si], hit.yloc[si], hit.zloc[si]], dtype=np.float64)
            # coordinates -> bins of the optical map.
            bins = np.empty(3, dtype=np.int64)
            for j in range(3):
                edges = optmap_edges[j].astype(np.float64)
                start = edges[0]
                width = edges[1] - edges[0]
                nbins = edges.shape[0] - 1
                bins[j] = int((loc[j] - start) / width)

                if bins[j] < 0 or bins[j] >= nbins:
                    bins[j] = -1  # normalize all out-of-bounds bins just to one end.

            if bins[0] == -1 or bins[1] == -1 or bins[2] == -1:
                mapw = 0.0
                detp = 0.0  # out-of-bounds of optmap
                steps_oob += 1
                energy_oob += edep
                vuv_primary_oob += vuv_step
            else:
                # get probabilities from map.
                mapw = optmap_weights[detidx, bins[0], bins[1], bins[2]]
                detp = mapw * map_scaling_evt
                if detp < 0:
                    steps_no_stats += 1
                    vuv_primary_no_stats += vuv_step
                    energy_no_stats += edep
                elif detp == 0.0:
                    vuv_primary_zero += vuv_step
                    steps_zero += 1
                    energy_zero += edep
                else:
                    vuv_primary_inb += vuv_step
                    steps_ib += 1
                    energy_ib += edep

            if return_pes_expectation_value:
                expected_pes_row += 0.0 if mapw <= 0.0 else vuv_step * mapw
                # output_index is the flat index of this step
                for mi in range(n_masks):
                    if mapw > 0.0 and expectation_masks[mi, output_index]:
                        expected_pes_masks[mi, rowid] += vuv_step * mapw
                if capped:
                    has_max_ph_hit[rowid] = True
                    output[output_index] = 0
                    output_index += 1
                    continue

            pois_cnt = 0 if detp <= 0.0 else rng.poisson(lam=vuv_step * detp)
            photons_in_hit += pois_cnt
            if max_pes_per_hit > 0 and photons_in_hit >= max_pes_per_hit:
                pois_cnt -= photons_in_hit - max_pes_per_hit
                has_max_ph_hit[rowid] = True
            output[output_index] = pois_cnt
            output_index += 1

        if return_pes_expectation_value:
            expected_pes[rowid] = expected_pes_row

    assert output_index == output_length

    return (
        output,
        expected_pes,
        expected_pes_masks,
        has_max_ph_hit,
        {
            "steps_oob": steps_oob,
            "steps_looped": steps_ib + steps_oob + steps_no_stats + steps_zero,
            "steps_no_stats": steps_no_stats,
            "steps_zero": steps_zero,
            "vuv_primary_looped": vuv_primary_inb
            + vuv_primary_oob
            + vuv_primary_no_stats
            + vuv_primary_zero,
            "vuv_primary_oob": vuv_primary_oob,
            "vuv_primary_no_stats": vuv_primary_no_stats,
            "vuv_primary_zero": vuv_primary_zero,
        },
        {
            "energy_oob": energy_oob,
            "energy_looped": energy_ib + energy_oob + energy_no_stats + energy_zero,
            "energy_no_stats": energy_no_stats,
            "energy_zero": energy_zero,
        },
    )


# - run with NUMBA_FULL_TRACEBACKS=1 NUMBA_BOUNDSCHECK=1 for testing/checking
# - cache=True does not work with outer prange, i.e. loading the cached file fails (numba bug?)
# - the output dictionary is not threadsafe, so parallel=True is not working with it.
@njit(parallel=False, nogil=True, cache=True)
def _iterate_stepwise_depositions_times(
    edep_hits, rng, scint_mat_params: sc.ComputedScintParams, output_length: int
):
    pdgid_map = {}
    output = np.empty(shape=output_length, dtype=np.float64)

    output_index = 0
    for rowid in range(len(edep_hits)):  # iterate hits
        hit = edep_hits[rowid]

        assert len(hit.particle) == len(hit.num_det_ph)
        # iterate steps inside the hit
        for si in range(len(hit.particle)):
            pois_cnt = hit.num_det_ph[si]
            if pois_cnt <= 0:
                continue

            # get the particle information.
            particle = hit.particle[si]
            if particle not in pdgid_map:
                pdgid_map[particle] = _pdgid_to_particle(particle)
            part = pdgid_map[particle]

            # get time spectrum.
            # note: we assume "immediate" propagation after scintillation.
            scint_times = sc.scintillate_times(scint_mat_params, part, pois_cnt, rng) + hit.time[si]
            assert len(scint_times) == pois_cnt
            output[output_index : output_index + len(scint_times)] = scint_times
            output_index += len(scint_times)

    assert output_index == output_length
    return output


ScintMaterial: TypeAlias = (
    Literal["lar", "pen", "fiber"] | tuple[sc.ScintConfig, tuple[pint.Quantity, ...]]
)


def _get_scint_params(material: ScintMaterial):
    if material == "lar":
        return sc.precompute_scintillation_params(
            lar.lar_scintillation_params(),
            lar.lar_lifetimes().as_tuple(),
        )
    if material == "pen":
        return sc.precompute_scintillation_params(
            pen.pen_scintillation_params(),
            (pen.pen_scint_timeconstant(),),
        )
    if material == "fiber":
        return sc.precompute_scintillation_params(
            fibers.fiber_core_scintillation_params(),
            (fibers.fiber_wls_timeconstant(),),
        )
    if isinstance(material, str):
        msg = f"unknown material {material} for scintillation"
        raise ValueError(msg)  # noqa: TRY004 (this is not a typy error)
    return sc.precompute_scintillation_params(*material)
