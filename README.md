# OFDM Communication Lab

An interactive Python simulation of a wireless OFDM physical layer, from random bits, UTF-8 text or RGB images to recovered payloads. Built with NumPy, SciPy, Matplotlib and Streamlit. The waveform is Wi-Fi-inspired, not standards-compliant or hardware-tested.

## Features

- BPSK, QPSK and Gray-coded 16/64/256-QAM; 64-point OFDM with cyclic prefix.
- AWGN and a fixed frequency-selective multipath channel; pilot and training-based channel estimation; ZF and MMSE in the basic simulator.
- Repeated-preamble timing and carrier-frequency-offset estimation, CFO correction and pilot common-phase tracking in the packet receiver.
- Rate-1/2 convolutional coding (constraint length 3), hard-decision Viterbi decoding, interleaving and CRC-16.
- Text and packetized image recovery; BER, EVM, PER, PSNR, PAPR and simulated goodput analysis.
- Heuristic SNR-based adaptive modulation and an interactive six-section Streamlit dashboard.

## Signal chain

```mermaid
flowchart TD
 A[Payload bits] --> B[CRC and optional FEC]
 B --> C[Interleave and pad]
 C --> D[Symbol mapping and OFDM IFFT]
 D --> E[CP and training preambles]
 E --> F[Multipath / AWGN / CFO / timing offset]
 F --> G[Synchronisation and FFT]
 G --> H[Channel estimation / ZF / phase tracking]
 H --> I[Demapping and deinterleaving]
 I --> J[Optional Viterbi and CRC check]
 J --> K[Recovered payload]
```

## System parameters

| Parameter | Value |
|---|---|
| Sampling rate | 20 MHz |
| FFT / CP | 64 / 16 samples |
| Data / pilot / null carriers | 48 / 4 / 12 |
| Subcarrier spacing | 312.5 kHz |
| OFDM symbol duration including CP | 4 µs |
| Nominal uncoded data rate | 12–96 Mbps (excludes framing overhead) |
| Multipath delays | 0, 2, 5, 8 samples |

## Run locally

Use Python 3 in a virtual environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. No ngrok account is required for local use.

## Dashboard

Choose Overview, Modem simulator, Text communication, Image communication, Performance laboratory or Adaptive modulation from the sidebar. The performance laboratory reads the saved CSV experiments; the other simulation controls run the Python modem.

## Selected recorded results

The following are finite simulation results from the included CSVs, not guaranteed link performance.

| Experiment | Recorded result |
|---|---|
| QPSK, AWGN, 10 dB waveform SNR | BER 2.7083e-4 |
| CFO estimation, 25 dB | Normalised CFO RMSE 0.002296 |
| Image experiment, 10 dB | BER 0.011393; PER 1; PSNR 22.98 dB |
| Image experiment, 20 and 30 dB | Zero observed bit and packet errors |
| Adaptive modulation, 40 dB | 32 Mbps simulated payload goodput |
| Hard-decision coding experiment, 5 dB information Eb/N0 | Coded BER 0.0018 vs uncoded 0.00547 |

The coding experiment is an isolated BPSK/AWGN comparison, not the full OFDM packet link. At low Eb/N0 the hard-decision code can perform worse than uncoded BPSK. Adaptive modulation does not always outperform fixed modulation (e.g. 15 dB in the saved experiment).

## Repository layout

```text
app.py                 Streamlit interface
modem.py               Reusable modem and packet algorithms
requirements.txt       Python dependencies
ofdm_results/          Saved CSV experiments
README.md              Project documentation
.gitignore             Local files excluded from Git
```

## Limitations

- Static multipath realization, simulated impairments, known packet metadata and no RF hardware or standard-compliance validation.
- Packet receiver uses ZF; basic simulator also offers MMSE. Gain-compensated MMSE hard decisions can coincide with ZF decisions.
- Adaptive modulation uses configured SNR thresholds rather than measured feedback; no ARQ or protected packet header.
- Goodput is based on simulated airtime and CRC-passing payloads, not wall-clock processing speed.
- Zero observed BER is not proof of zero error probability. Saved curves use finite trials and selected channel conditions.

## Future work

Time-varying channels, soft-decision decoding, robust link adaptation, protected frame headers and SDR validation.
