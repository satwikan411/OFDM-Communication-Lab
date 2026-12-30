import numpy as np
import time
from scipy.special import erfc
rng = np.random.default_rng(42)


N_FFT = 64

N_CP = 16

N_DATA = 48

N_PILOTS = 4

N_NULL = 12

N_OFDM_SYMBOLS = 1000

MODULATION = 'QPSK'

SNR_dB = 15

BITS_PER_SYMBOL = {'BPSK': 1, 'QPSK': 2, '16QAM': 4, '64QAM': 6}

k = BITS_PER_SYMBOL[MODULATION]

N_BITS = N_OFDM_SYMBOLS * N_DATA * k

def qpsk_modulate(bits):
    bit_pairs = bits.reshape(-1, 2)
    I = 1 - 2 * bit_pairs[:, 0]
    Q = 1 - 2 * bit_pairs[:, 1]
    symbols = (I + 1j * Q) / np.sqrt(2)
    return symbols

def qpsk_demodulate(symbols):
    I_bits = (symbols.real < 0).astype(int)
    Q_bits = (symbols.imag < 0).astype(int)
    bits = np.column_stack((I_bits, Q_bits))
    return bits.flatten()

def awgn(signal, snr_db):
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))
    return signal + noise

active_subcarriers = np.concatenate((np.arange(-26, 0), np.arange(1, 27)))

pilot_subcarriers = np.array([-21, -7, 7, 21])

data_subcarriers = np.setdiff1d(active_subcarriers, pilot_subcarriers)

data_indices = data_subcarriers % N_FFT

pilot_indices = pilot_subcarriers % N_FFT

null_indices = np.setdiff1d(np.arange(N_FFT), np.concatenate((data_indices, pilot_indices)))

pilot_symbols = np.ones(N_PILOTS, dtype=complex)

def ofdm_transmitter(data_symbols):
    data_blocks = data_symbols.reshape(-1, N_DATA)
    num_blocks = data_blocks.shape[0]
    X = np.zeros((num_blocks, N_FFT), dtype=complex)
    X[:, data_indices] = data_blocks
    X[:, pilot_indices] = pilot_symbols
    x = np.fft.ifft(X, axis=1, norm='ortho')
    cp = x[:, -N_CP:]
    x_cp = np.concatenate((cp, x), axis=1)
    tx_signal = x_cp.flatten()
    return (tx_signal, X, x_cp)

def ofdm_receiver(rx_signal):
    rx_blocks = rx_signal.reshape(-1, N_FFT + N_CP)
    rx_no_cp = rx_blocks[:, N_CP:]
    Y = np.fft.fft(rx_no_cp, axis=1, norm='ortho')
    rx_data = Y[:, data_indices]
    rx_symbols = rx_data.flatten()
    return (rx_symbols, Y)

path_delays = np.array([0, 2, 5, 8])

path_power_db = np.array([0, -3, -6, -9])

path_power = 10 ** (path_power_db / 10)

path_power = path_power / np.sum(path_power)

channel_rng = np.random.default_rng(123)

path_gains = np.sqrt(path_power / 2) * (channel_rng.standard_normal(len(path_delays)) + 1j * channel_rng.standard_normal(len(path_delays)))

h = np.zeros(max(path_delays) + 1, dtype=complex)

h[path_delays] = path_gains

H = np.fft.fft(h, N_FFT)

def calculate_evm(reference, received):
    return 100 * np.sqrt(np.mean(np.abs(received - reference) ** 2) / np.mean(np.abs(reference) ** 2))

def estimate_channel_ls(Y):
    Y_pilots = Y[:, pilot_indices]
    H_pilots = Y_pilots / pilot_symbols
    H_pilots_avg = np.mean(H_pilots, axis=0)
    H_real = np.interp(active_subcarriers, pilot_subcarriers, H_pilots_avg.real)
    H_imag = np.interp(active_subcarriers, pilot_subcarriers, H_pilots_avg.imag)
    H_active = H_real + 1j * H_imag
    H_est = np.zeros(N_FFT, dtype=complex)
    H_est[active_subcarriers % N_FFT] = H_active
    return (H_est, H_pilots_avg)

active_indices = active_subcarriers % N_FFT

training_grid = np.zeros(N_FFT, dtype=complex)

training_grid[active_indices] = 1

training_time = np.fft.ifft(training_grid, norm='ortho')

training_cp = np.concatenate((training_time[-N_CP:], training_time))

MOD_ORDERS = {'BPSK': 2, 'QPSK': 4, '16QAM': 16, '64QAM': 64, '256QAM': 256}

def get_constellation(modulation):
    M = MOD_ORDERS[modulation]
    k = int(np.log2(M))
    indices = np.arange(M)
    labels = indices[:, None] >> np.arange(k - 1, -1, -1) & 1
    if M == 2:
        constellation = 1 - 2 * indices
        return (constellation.astype(complex), labels)
    if M == 4:
        constellation = (1 - 2 * labels[:, 0] + 1j * (1 - 2 * labels[:, 1])) / np.sqrt(2)
        return (constellation, labels)
    L = int(np.sqrt(M))
    levels = np.arange(L)
    gray = levels ^ levels >> 1
    gray_to_level = np.argsort(gray)
    amplitude = 2 * gray_to_level - (L - 1)
    I_index = indices // L
    Q_index = indices % L
    constellation = amplitude[I_index] + 1j * amplitude[Q_index]
    constellation = constellation / np.sqrt(np.mean(np.abs(constellation) ** 2))
    return (constellation, labels)

def modulate(bits, modulation):
    constellation, labels = get_constellation(modulation)
    k = labels.shape[1]
    bits = np.asarray(bits, dtype=int).flatten()
    if len(bits) % k != 0:
        raise ValueError('Bit length must be divisible by bits/symbol')
    bit_groups = bits.reshape(-1, k)
    weights = 2 ** np.arange(k - 1, -1, -1)
    symbol_indices = bit_groups @ weights
    return constellation[symbol_indices]

def demodulate(symbols, modulation):
    constellation, labels = get_constellation(modulation)
    symbols = np.asarray(symbols).flatten()
    detected_indices = []
    batch_size = 4096
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        distances = np.abs(batch[:, None] - constellation[None, :]) ** 2
        nearest = np.argmin(distances, axis=1)
        detected_indices.append(nearest)
    detected_indices = np.concatenate(detected_indices)
    return labels[detected_indices].flatten()

def simulate_ofdm(modulation='QPSK', snr_db=20, num_blocks=1000, channel_type='AWGN', equalizer='ZF', csi='Training'):
    M = MOD_ORDERS[modulation]
    k = int(np.log2(M))
    bits = rng.integers(0, 2, size=num_blocks * N_DATA * k)
    symbols = modulate(bits, modulation)
    signal, grid, blocks = ofdm_transmitter(symbols)
    if channel_type == 'AWGN':
        h_channel = np.array([1 + 0j])
    elif channel_type == 'Multipath':
        h_channel = h.copy()
    else:
        raise ValueError('Unknown channel type')
    H_channel = np.fft.fft(h_channel, N_FFT)
    frame = np.concatenate((training_cp, signal))
    clean = np.convolve(frame, h_channel)[:len(frame)]
    noise_var = np.mean(np.abs(clean) ** 2) / 10 ** (snr_db / 10)
    received = awgn(clean, snr_db)
    block_length = N_FFT + N_CP
    Y_train = np.fft.fft(received[N_CP:block_length], norm='ortho')
    H_est = np.zeros(N_FFT, dtype=complex)
    H_est[active_indices] = Y_train[active_indices] / training_grid[active_indices]
    _, Y = ofdm_receiver(received[block_length:])
    Y_data = Y[:, data_indices]
    if csi == 'Perfect':
        H_used = H_channel[data_indices]
    elif csi == 'Training':
        H_used = H_est[data_indices]
    else:
        raise ValueError('Unknown CSI type')
    if equalizer == 'ZF':
        G = np.conj(H_used) / np.maximum(np.abs(H_used) ** 2, 1e-12)
    elif equalizer == 'MMSE':
        G = np.conj(H_used) / (np.abs(H_used) ** 2 + noise_var)
    elif equalizer == 'None':
        G = np.ones_like(H_used)
    else:
        raise ValueError('Unknown equalizer')
    equalized = Y_data * G
    if equalizer == 'MMSE':
        effective_gain = G * H_used
        decision_symbols = equalized / np.maximum(effective_gain.real, 1e-12)
    else:
        decision_symbols = equalized
    rx_symbols = decision_symbols.flatten()
    rx_bits = demodulate(rx_symbols, modulation)
    errors = np.sum(bits != rx_bits)
    ber = errors / len(bits)
    evm = calculate_evm(symbols, equalized.flatten())
    decision_evm = calculate_evm(symbols, rx_symbols)
    nmse = np.sum(np.abs(H_channel[active_indices] - H_est[active_indices]) ** 2) / np.sum(np.abs(H_channel[active_indices]) ** 2)
    return {'modulation': modulation, 'snr_db': snr_db, 'ber': ber, 'bit_errors': errors, 'total_bits': len(bits), 'evm': evm, 'decision_evm': decision_evm, 'nmse': nmse, 'tx_bits': bits, 'rx_bits': rx_bits, 'tx_symbols': symbols, 'rx_symbols': rx_symbols, 'tx_signal': signal, 'rx_signal': received, 'tx_blocks': blocks, 'H_actual': H_channel, 'H_estimated': H_est}

FS = 20000000.0

subcarrier_spacing = FS / N_FFT

T_useful = N_FFT / FS

T_cp = N_CP / FS

T_ofdm = T_useful + T_cp

def calculate_papr(grid, oversampling=4):
    N = grid.shape[1]
    N_os = N * oversampling
    shifted = np.fft.fftshift(grid, axes=1)
    pad = (N_os - N) // 2
    padded = np.pad(shifted, ((0, 0), (pad, pad)))
    x_os = np.fft.ifft(np.fft.ifftshift(padded, axes=1), axis=1, norm='ortho') * np.sqrt(oversampling)
    power = np.abs(x_os) ** 2
    peak_power = np.max(power, axis=1)
    average_power = np.mean(power, axis=1)
    papr_db = 10 * np.log10(peak_power / average_power)
    return papr_db

def apply_cfo(signal, epsilon):
    n = np.arange(len(signal))
    phase_rotation = np.exp(1j * 2 * np.pi * epsilon * n / N_FFT)
    return signal * phase_rotation

def apply_timing_offset(signal, delay):
    if delay < 0:
        raise ValueError('Delay must be non-negative')
    prefix = np.zeros(delay, dtype=complex)
    return np.concatenate((prefix, signal))

sync_rng = np.random.default_rng(2027)

L_SYNC = N_FFT // 2

sync_bits = sync_rng.integers(0, 2, size=2 * L_SYNC)

sync_half = qpsk_modulate(sync_bits)

sync_useful = np.concatenate((sync_half, sync_half))

sync_preamble = np.concatenate((sync_useful[-N_CP:], sync_useful))

def estimate_sync(received, search_length=200):
    L = L_SYNC
    search_length = min(search_length, len(received) - 2 * L + 1)
    P = np.zeros(search_length, dtype=complex)
    R = np.zeros(search_length)
    for d in range(search_length):
        first = received[d:d + L]
        second = received[d + L:d + 2 * L]
        P[d] = np.vdot(first, second)
        R[d] = 0.5 * (np.sum(np.abs(first) ** 2) + np.sum(np.abs(second) ** 2))
    metric = np.abs(P) ** 2 / (R ** 2 + 1e-12)
    coarse_index = np.argmax(metric)
    epsilon_est = np.angle(P[coarse_index]) * N_FFT / (2 * np.pi * L)
    return (coarse_index, epsilon_est, metric)

def correct_cfo(received, epsilon_est):
    n = np.arange(len(received))
    correction = np.exp(-1j * 2 * np.pi * epsilon_est * n / N_FFT)
    return received * correction

def fine_timing(received, preamble, search_length=200):
    Np = len(preamble)
    search_length = min(search_length, len(received) - Np + 1)
    correlation = np.zeros(search_length)
    preamble_energy = np.sum(np.abs(preamble) ** 2)
    for d in range(search_length):
        segment = received[d:d + Np]
        numerator = np.abs(np.vdot(preamble, segment)) ** 2
        denominator = preamble_energy * np.sum(np.abs(segment) ** 2)
        correlation[d] = numerator / (denominator + 1e-12)
    timing_est = np.argmax(correlation)
    return (timing_est, correlation)

def synchronized_receiver(received, modulation, num_blocks, search_length=200):
    coarse, eps_est, metric = estimate_sync(received, search_length)
    corrected = correct_cfo(received, eps_est)
    start, fine_metric = fine_timing(corrected, sync_preamble, search_length)
    block_length = N_FFT + N_CP
    training_start = start + len(sync_preamble)
    training_end = training_start + block_length
    received_training = corrected[training_start:training_end]
    if len(received_training) != block_length:
        raise ValueError('Incomplete training symbol')
    Y_train = np.fft.fft(received_training[N_CP:], norm='ortho')
    H_est = np.zeros(N_FFT, dtype=complex)
    H_est[active_indices] = Y_train[active_indices] / training_grid[active_indices]
    data_start = training_end
    data_end = data_start + num_blocks * block_length
    received_data = corrected[data_start:data_end]
    if len(received_data) != num_blocks * block_length:
        raise ValueError('Incomplete data frame. Check timing estimate.')
    _, Y = ofdm_receiver(received_data)
    H_data_est = H_est[data_indices]
    G_zf = np.conj(H_data_est) / np.maximum(np.abs(H_data_est) ** 2, 1e-12)
    X_equalized = Y[:, data_indices] * G_zf
    Y_pilots = Y[:, pilot_indices]
    expected_pilots = H_est[pilot_indices] * pilot_symbols
    phase_error = np.angle(np.sum(Y_pilots * np.conj(expected_pilots), axis=1))
    X_corrected = X_equalized * np.exp(-1j * phase_error[:, None])
    recovered_symbols = X_corrected.flatten()
    recovered_bits = demodulate(recovered_symbols, modulation)
    return {'bits': recovered_bits, 'symbols': recovered_symbols, 'symbols_before_phase_tracking': X_equalized.flatten(), 'timing_est': start, 'cfo_est': eps_est, 'H_est': H_est, 'timing_metric': metric, 'fine_metric': fine_metric, 'phase_error': phase_error}

def convolutional_encode(bits):
    bits = np.asarray(bits, dtype=int).flatten()
    terminated_bits = np.concatenate((bits, [0, 0]))
    memory1 = 0
    memory2 = 0
    encoded = []
    for bit in terminated_bits:
        output1 = bit ^ memory1 ^ memory2
        output2 = bit ^ memory2
        encoded.extend([output1, output2])
        memory2 = memory1
        memory1 = bit
    return np.array(encoded, dtype=int)

NUM_STATES = 4

next_state = np.zeros((NUM_STATES, 2), dtype=int)

output_table = np.zeros((NUM_STATES, 2, 2), dtype=int)

for state in range(NUM_STATES):
    memory1 = state >> 1 & 1
    memory2 = state & 1
    for bit in [0, 1]:
        output1 = bit ^ memory1 ^ memory2
        output2 = bit ^ memory2
        new_state = bit << 1 | memory1
        next_state[state, bit] = new_state
        output_table[state, bit] = [output1, output2]

viterbi_decode_reference = None

def viterbi_decode_reference(received_bits):
    received_bits = np.asarray(received_bits, dtype=int).flatten()
    if len(received_bits) % 2 != 0:
        raise ValueError('Invalid coded bit length')
    received_pairs = received_bits.reshape(-1, 2)
    T = len(received_pairs)
    path_metrics = np.full(NUM_STATES, np.inf)
    path_metrics[0] = 0
    previous_states = np.zeros((T, NUM_STATES), dtype=int)
    previous_inputs = np.zeros((T, NUM_STATES), dtype=int)
    for t in range(T):
        new_metrics = np.full(NUM_STATES, np.inf)
        for state in range(NUM_STATES):
            for bit in [0, 1]:
                ns = next_state[state, bit]
                expected = output_table[state, bit]
                branch_metric = np.sum(received_pairs[t] != expected)
                candidate_metric = path_metrics[state] + branch_metric
                if candidate_metric < new_metrics[ns]:
                    new_metrics[ns] = candidate_metric
                    previous_states[t, ns] = state
                    previous_inputs[t, ns] = bit
        path_metrics = new_metrics
    state = 0
    decoded = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        decoded[t] = previous_inputs[t, state]
        state = previous_states[t, state]
    return decoded[:-2]

def interleave(bits, seed=2027):
    bits = np.asarray(bits)
    local_rng = np.random.default_rng(seed)
    permutation = local_rng.permutation(len(bits))
    return bits[permutation]

def deinterleave(bits, seed=2027):
    bits = np.asarray(bits)
    local_rng = np.random.default_rng(seed)
    permutation = local_rng.permutation(len(bits))
    inverse_permutation = np.argsort(permutation)
    return bits[inverse_permutation]

def crc16(bits):
    crc = 65535
    polynomial = 4129
    for bit in bits:
        feedback = crc >> 15 & 1 ^ int(bit)
        crc = crc << 1 & 65535
        if feedback:
            crc ^= polynomial
    return crc

def append_crc(bits):
    bits = np.asarray(bits, dtype=int)
    checksum = crc16(bits)
    crc_bits = np.array([checksum >> i & 1 for i in range(15, -1, -1)])
    return np.concatenate((bits, crc_bits))

def check_crc(packet):
    packet = np.asarray(packet, dtype=int)
    if len(packet) < 16:
        return False
    payload = packet[:-16]
    received_crc = packet[-16:]
    checksum = crc16(payload)
    expected_crc = np.array([checksum >> i & 1 for i in range(15, -1, -1)])
    return np.array_equal(received_crc, expected_crc)

def transmit_packet(payload_bits, modulation='QPSK', snr_db=20, coding=True, channel_type='Multipath', cfo=0.1, timing_delay=37):
    payload_bits = np.asarray(payload_bits, dtype=int).flatten()
    packet_bits = append_crc(payload_bits)
    if coding:
        coded_bits = convolutional_encode(packet_bits)
    else:
        coded_bits = packet_bits.copy()
    coded_length = len(coded_bits)
    interleaved_bits = interleave(coded_bits)
    k = int(np.log2(MOD_ORDERS[modulation]))
    bits_per_block = N_DATA * k
    padding = -len(interleaved_bits) % bits_per_block
    padded_bits = np.pad(interleaved_bits, (0, padding))
    num_blocks = len(padded_bits) // bits_per_block
    symbols = modulate(padded_bits, modulation)
    signal, grid, blocks = ofdm_transmitter(symbols)
    frame = np.concatenate((sync_preamble, training_cp, signal))
    if channel_type == 'Multipath':
        h_channel = h.copy()
    elif channel_type == 'AWGN':
        h_channel = np.array([1 + 0j])
    else:
        raise ValueError('Unknown channel')
    clean = np.convolve(frame, h_channel)
    clean = np.pad(clean, (0, N_CP))
    delayed = apply_timing_offset(clean, timing_delay)
    impaired = apply_cfo(delayed, cfo)
    received = awgn(impaired, snr_db)
    result = synchronized_receiver(received, modulation, num_blocks)
    detected_interleaved = result['bits'][:coded_length]
    detected_coded = deinterleave(detected_interleaved)
    raw_ber = np.mean(detected_coded != coded_bits)
    if coding:
        decoded_packet = viterbi_decode(detected_coded)
    else:
        decoded_packet = detected_coded
    crc_pass = check_crc(decoded_packet)
    recovered_payload = decoded_packet[:-16]
    final_ber = np.mean(payload_bits != recovered_payload)
    duration = len(frame) / FS
    goodput = len(payload_bits) / duration if crc_pass else 0
    return {'payload_bits': payload_bits, 'recovered_bits': recovered_payload, 'raw_ber': raw_ber, 'final_ber': final_ber, 'crc_pass': crc_pass, 'coding': coding, 'modulation': modulation, 'num_blocks': num_blocks, 'padding_bits': padding, 'frame_duration': duration, 'goodput': goodput, 'tx_symbols': symbols, 'rx_symbols': result['symbols'], 'timing_est': result['timing_est'], 'cfo_est': result['cfo_est'], 'H_est': result['H_est']}

def text_to_bits(text):
    encoded = text.encode('utf-8')
    byte_array = np.frombuffer(encoded, dtype=np.uint8)
    bits = np.unpackbits(byte_array)
    return bits.astype(int)

def bits_to_text(bits):
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) % 8 != 0:
        raise ValueError('Bit length must be divisible by 8')
    byte_array = np.packbits(bits)
    return byte_array.tobytes().decode('utf-8', errors='replace')

def image_to_bits(image):
    array = np.asarray(image, dtype=np.uint8)
    bits = np.unpackbits(array.flatten())
    return (bits.astype(int), array.shape)

def bits_to_image(bits, shape):
    bits = np.asarray(bits, dtype=np.uint8)
    pixels = np.packbits(bits)
    return pixels.reshape(shape)

def create_packets(bits, packet_size=4096):
    return [bits[start:start + packet_size] for start in range(0, len(bits), packet_size)]

def transmit_image(image, modulation='QPSK', snr_db=25, coding=True, channel_type='Multipath', packet_size=4096, discard_failed=True, cfo=0.1, verbose=True):
    bits, shape = image_to_bits(image)
    packets = create_packets(bits, packet_size)
    received_packets = []
    successful_packets = 0
    sync_failures = 0
    total_errors = 0
    total_duration = 0
    successful_bits = 0
    start_time = time.perf_counter()
    for i, packet in enumerate(packets):
        try:
            result = transmit_packet(packet, modulation=modulation, snr_db=snr_db, coding=coding, channel_type=channel_type, cfo=cfo, timing_delay=37)
            recovered = result['recovered_bits']
            crc_pass = result['crc_pass']
            duration = result['frame_duration']
        except ValueError:
            recovered = np.zeros_like(packet)
            crc_pass = False
            sync_failures += 1
            k = int(np.log2(MOD_ORDERS[modulation]))
            coded_length = len(packet) + 16
            if coding:
                coded_length = 2 * (coded_length + 2)
            n_blocks = int(np.ceil(coded_length / (N_DATA * k)))
            duration = (n_blocks + 2) * (N_FFT + N_CP) / FS
        total_duration += duration
        if crc_pass:
            successful_packets += 1
            successful_bits += len(packet)
        elif discard_failed:
            recovered = np.zeros_like(packet)
        total_errors += np.sum(packet != recovered)
        received_packets.append(recovered)
        if verbose and ((i + 1) % 10 == 0 or i + 1 == len(packets)):
            print(f'Processed {i + 1}/{len(packets)} packets')
    recovered_bits = np.concatenate(received_packets)
    recovered_image = bits_to_image(recovered_bits, shape)
    per = 1 - successful_packets / len(packets)
    runtime = time.perf_counter() - start_time
    return {'image': recovered_image, 'ber': total_errors / len(bits), 'per': per, 'total_packets': len(packets), 'successful_packets': successful_packets, 'failed_packets': len(packets) - successful_packets, 'sync_failures': sync_failures, 'goodput': successful_bits / total_duration, 'airtime': total_duration, 'runtime': runtime}

def calculate_image_metrics(original, recovered):
    original = original.astype(np.float64)
    recovered = recovered.astype(np.float64)
    mse = np.mean((original - recovered) ** 2)
    if mse == 0:
        psnr = np.inf
    else:
        psnr = 10 * np.log10(255 ** 2 / mse)
    return (mse, psnr)

def select_modulation(snr_db):
    if snr_db < 8:
        return 'BPSK'
    elif snr_db < 15:
        return 'QPSK'
    elif snr_db < 23:
        return '16QAM'
    elif snr_db < 30:
        return '64QAM'
    else:
        return '256QAM'


# Vectorised branch metrics; preserve original tie-breaking order.
_pred = np.array([[0,1],[2,3],[0,1],[2,3]])
_input = np.array([0,0,1,1])
_expected = output_table[_pred, _input[:,None]]
def viterbi_decode(received_bits):
    r = np.asarray(received_bits,dtype=int).ravel()
    if len(r)<4 or len(r)%2: raise ValueError('Invalid coded length')
    pairs = r.reshape(-1,2)
    branch = np.sum(pairs[:,None,None,:] != _expected[None,:,:,:],axis=-1)
    metrics = np.array([0.,np.inf,np.inf,np.inf])
    history = np.empty((len(pairs),4),dtype=np.uint8)
    for t,b in enumerate(branch):
        cost = metrics[_pred]+b
        choice = np.argmin(cost,axis=1)
        metrics = cost[np.arange(4),choice]
        history[t] = choice
    state=0
    decoded=np.empty(len(pairs),dtype=int)
    for t in range(len(pairs)-1,-1,-1):
        decoded[t]=_input[state]
        state=_pred[state,history[t,state]]
    return decoded[:-2]
