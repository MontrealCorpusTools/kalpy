"""Tests of the bindings of Kaldi's mel-computations.h

Checked against closed-form results, and against Kaldi's Fbank.
"""

import numpy as np
import pytest

from _kalpy import feat
from _kalpy.matrix import FloatVector


def float_vector(values):
    vector = FloatVector()
    vector.from_numpy(np.asarray(values, dtype=np.float32))
    return vector


def test_mel_banks():
    frame_opts = feat.FrameExtractionOptions()
    opts = feat.MelBanksOptions(23)
    opts.low_freq = 20
    banks = feat.MelBanks(opts, frame_opts, 1.0)
    assert banks.NumBins() == 23
    centers = banks.GetCenterFreqs().numpy()
    assert np.all(np.diff(centers) > 0)
    assert len(banks.GetBins()) == 23
    assert feat.MelBanks(banks).NumBins() == 23

    assert feat.MelBanks.MelScale(1000.0) == pytest.approx(1127 * np.log(1 + 1000 / 700))
    assert feat.MelBanks.InverseMelScale(feat.MelBanks.MelScale(1000.0)) == pytest.approx(1000.0)

    warped = feat.MelBanks(opts, frame_opts, 0.9).GetCenterFreqs().numpy()
    assert not np.allclose(warped, centers)
    assert feat.MelBanks.VtlnWarpFreq(100, 7500, 20, 8000, 0.9, 10000) == 10000
    assert feat.MelBanks.VtlnWarpFreq(100, 7500, 20, 8000, 0.9, 1000) == pytest.approx(1000 / 0.9)

    with pytest.raises(ValueError, match="dimension"):
        banks.Compute(FloatVector(257), FloatVector(3))
    with pytest.raises(ValueError, match="too small"):
        banks.Compute(FloatVector(10), FloatVector(23))

    # htk mode floors the energies at 1
    opts.htk_mode = True
    out = FloatVector(23)
    feat.MelBanks(opts, frame_opts, 1.0).Compute(FloatVector(257), out)
    assert np.all(out.numpy() == 1)

    with pytest.raises(RuntimeError):
        feat.MelBanks(feat.MelBanksOptions(2), frame_opts, 1.0)
    with pytest.raises(ValueError, match="num_bins is too large"):
        feat.MelBanks(feat.MelBanksOptions(200), frame_opts, 1.0)
    frame_opts.frame_length_ms = 0
    with pytest.raises(ValueError, match="window is too small"):
        feat.MelBanks(opts, frame_opts, 1.0)


def test_mel_banks_fbank():
    # power spectra projected on the mel banks give Kaldi's filterbanks
    wave = np.round(1000 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
    opts = feat.FbankOptions()
    opts.frame_opts.dither = 0
    fbank = feat.Fbank(opts).compute(wave).numpy()

    # Kaldi's default frames: 25 ms every 10 ms, without DC offset,
    # preemphasized, in a Povey window, padded to 512 samples
    frames = np.lib.stride_tricks.sliding_window_view(wave.astype(np.float64), 400)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames - 0.97 * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    power = np.abs(np.fft.rfft(frames, 512)) ** 2

    banks = feat.MelBanks(opts.mel_opts, opts.frame_opts, 1.0)
    out = FloatVector(banks.NumBins())
    assert len(power) == len(fbank)
    for frame, expected in zip(power, fbank):
        banks.Compute(float_vector(frame), out)
        assert np.log(out.numpy()) == pytest.approx(expected, rel=1e-4, abs=1e-4)


def test_equal_loudness():
    banks = feat.MelBanks(feat.MelBanksOptions(23), feat.FrameExtractionOptions(), 1.0)
    weights = FloatVector()
    feat.GetEqualLoudnessVector(banks, weights)
    fsq = banks.GetCenterFreqs().numpy().astype(np.float64) ** 2
    fsub = fsq / (fsq + 1.6e5)
    assert weights.numpy() == pytest.approx(
        fsub * fsub * (fsq + 1.44e6) / (fsq + 9.61e6), rel=1e-5
    )


def test_lpc():
    # an AR(2) process x[n] = 1.3 x[n-1] - 0.6 x[n-2] + e[n]
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(100000)
    signal = np.zeros_like(noise)
    for n in range(2, len(signal)):
        signal[n] = 1.3 * signal[n - 1] - 0.6 * signal[n - 2] + noise[n]
    autocorr = [np.dot(signal[: len(signal) - k], signal[k:]) / len(signal) for k in range(3)]

    lpc = FloatVector(2)
    residual_log_energy = feat.ComputeLpc(float_vector(autocorr), lpc)
    # Kaldi's sign convention: A(z) = 1 + sum_k lpc[k] z^-(k+1)
    assert lpc.numpy() == pytest.approx([-1.3, 0.6], abs=0.02)
    assert residual_log_energy == pytest.approx(0, abs=0.02)  # log of the unit noise variance

    with pytest.raises(ValueError, match="one dimension less"):
        feat.ComputeLpc(float_vector(autocorr), FloatVector(3))
    with pytest.raises(ValueError, match="one dimension less"):
        feat.ComputeLpc(FloatVector(), FloatVector())

    # the cepstrum of 1 / (1 - a z^-1) is c_n = a^n / n
    cepstrum = feat.lpc2cepstrum(5, float_vector([-0.5, 0, 0, 0, 0])).numpy()
    assert cepstrum == pytest.approx([0.5**n / n for n in range(1, 6)])
    with pytest.raises(ValueError, match="at least"):
        feat.lpc2cepstrum(5, FloatVector(3))

    coeffs = FloatVector(3)
    feat.ComputeLifterCoeffs(22, coeffs)
    assert coeffs.numpy() == pytest.approx(1 + 11 * np.sin(np.pi * np.arange(3) / 22))
