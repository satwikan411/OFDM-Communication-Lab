from pathlib import Path
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st
import modem as m

st.set_page_config(page_title='OFDM Communication Lab', page_icon='📡', layout='wide')
st.title('OFDM Communication Lab')
st.caption('Python-based wireless physical-layer simulator | Educational, Wi-Fi-inspired waveform')
page=st.sidebar.radio('Laboratory', ['Overview','Modem simulator','Text communication','Image communication','Performance laboratory','Adaptive modulation'])
mods=list(m.MOD_ORDERS)

def controls(packet=False):
    mod=st.sidebar.selectbox('Modulation',mods,index=1)
    snr=st.sidebar.slider('Waveform SNR (dB)',0,40,25)
    channel=st.sidebar.selectbox('Channel',['Multipath','AWGN'])
    if packet:
        coding=st.sidebar.checkbox('Convolutional coding',True)
        cfo=st.sidebar.slider('Normalised CFO',-.4,.4,.1,.05)
        return dict(modulation=mod,snr_db=snr,channel_type=channel,coding=coding,cfo=cfo)
    return dict(modulation=mod,snr_db=snr,channel_type=channel)

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)

def constellation(r,mod):
    fig,ax=plt.subplots(figsize=(5,4))
    z=r['rx_symbols'][:4000]; ideal,_=m.get_constellation(mod)
    ax.scatter(z.real,z.imag,s=5,alpha=.35,label='Received')
    ax.scatter(ideal.real,ideal.imag,s=20,marker='+',label='Ideal')
    ax.set(xlabel='In-phase',ylabel='Quadrature',title='Received constellation'); ax.axis('equal'); ax.grid(); ax.legend()
    st.pyplot(fig); plt.close(fig)

def packet_metrics(r):
    metrics([('Raw BER',f"{r['raw_ber']:.3g}"),('Decoded BER',f"{r['final_ber']:.3g}"),('CRC','PASS' if r['crc_pass'] else 'FAIL'),('Goodput',f"{r['goodput']/1e6:.2f} Mbps")])
    st.write(f"Estimated timing: {r['timing_est']} samples | Estimated CFO: {r['cfo_est']:.4f} | Airtime: {r['frame_duration']*1e6:.1f} µs")

if page=='Overview':
    st.subheader('System architecture')
    st.code('Payload → CRC → FEC → Interleaver → Mapper → IFFT + CP\n→ Preambles → Wireless channel → Synchronisation → FFT\n→ Channel estimation / equalisation → Demapper → Deinterleaver\n→ Viterbi decoder → CRC check → Recovered payload',language=None)
    metrics([('FFT',64),('CP samples',16),('Data carriers',48),('Sampling rate','20 MHz')])
    st.write('Five modulation orders, AWGN and fixed multipath, training-based channel estimation, ZF/MMSE, CFO and timing recovery, convolutional coding and CRC-16.')
    st.info('Simulation only. Packet receiver uses known frame configuration; multipath is a fixed realization. No hardware, feedback protocol or standards compliance is claimed.')
elif page=='Modem simulator':
    p=controls(); p['equalizer']=st.sidebar.selectbox('Equaliser',['ZF','MMSE','None']); p['csi']=st.sidebar.selectbox('CSI',['Training','Perfect']); p['num_blocks']=st.sidebar.slider('OFDM blocks',50,1000,300,50)
    st.caption('Aligned, uncoded OFDM experiment. CFO and timing impairments are available in the packet sections.')
    if st.button('Run modem',type='primary'):
        r=m.simulate_ofdm(**p)
        metrics([('BER',f"{r['ber']:.3g}"),('EVM',f"{r['evm']:.2f}%"),('Training NMSE',f"{r['nmse']:.3g}"),('Bit errors',int(r['bit_errors']))])
        a,b=st.columns(2)
        with a: constellation(r,p['modulation'])
        with b:
            fig,ax=plt.subplots(); idx=m.active_indices; x=m.active_subcarriers
            ax.plot(x,20*np.log10(np.maximum(abs(r['H_actual'][idx]),1e-12)),label='Actual'); ax.plot(x,20*np.log10(np.maximum(abs(r['H_estimated'][idx]),1e-12)),label='Estimated'); ax.set(xlabel='Subcarrier',ylabel='Magnitude (dB)',title='Channel response'); ax.legend(); ax.grid(); st.pyplot(fig); plt.close(fig)
        a,b=st.columns(2)
        with a:
            fig,ax=plt.subplots(); ax.plot(np.arange(400)/m.FS*1e6,r['tx_signal'][:400].real); ax.set(xlabel='Time (µs)',ylabel='Real amplitude',title='Transmit waveform'); st.pyplot(fig); plt.close(fig)
        with b:
            z=r['tx_signal']; n=min(len(z),4096); spec=np.fft.fftshift(np.fft.fft(z[:n]*np.hanning(n))); f=np.fft.fftshift(np.fft.fftfreq(n,1/m.FS))/1e6
            fig,ax=plt.subplots(); ax.plot(f,20*np.log10(np.maximum(abs(spec)/max(abs(spec)),1e-12))); ax.set(xlabel='Frequency (MHz)',ylabel='Relative magnitude (dB)',title='Transmit spectrum'); st.pyplot(fig); plt.close(fig)
elif page=='Text communication':
    p=controls(True); text=st.text_area('Message','Hello from IIT Kharagpur!',max_chars=1000)
    if st.button('Transmit text',type='primary') and text:
        try:
            r=m.transmit_packet(m.text_to_bits(text),**p); packet_metrics(r); st.write('Recovered message'); st.code(m.bits_to_text(r['recovered_bits']),language=None); constellation(r,p['modulation'])
            if not r['crc_pass']: st.warning('CRC failed: recovered text is not verified.')
        except ValueError as e: st.error(f'Receiver acquisition failed: {e}')
elif page=='Image communication':
    p=controls(True); size=st.sidebar.selectbox('Maximum image dimension',[32,64,128],index=1); p['packet_size']=st.sidebar.selectbox('Packet bits',[1024,2048,4096],index=2); p['discard_failed']=st.sidebar.checkbox('Discard CRC-failed packets',True)
    upload=st.file_uploader('Upload image',type=['png','jpg','jpeg'])
    if upload:
        try:
            im=Image.open(upload).convert('RGB'); im.thumbnail((size,size)); arr=np.array(im); st.image(arr,caption='Transmitted image',width=240)
            if st.button('Transmit image',type='primary'):
                with st.spinner('Transmitting packets…'): r=m.transmit_image(arr,**p,verbose=False)
                mse,psnr=m.calculate_image_metrics(arr,r['image']); metrics([('Reconstructed BER',f"{r['ber']:.3g}"),('PER',f"{r['per']:.1%}"),('PSNR',f'{psnr:.2f} dB'),('Goodput',f"{r['goodput']/1e6:.2f} Mbps")]); a,b=st.columns(2); a.image(arr,caption='Original'); b.image(r['image'],caption='Recovered'); st.write(f"Packets passed: {r['successful_packets']}/{r['total_packets']} | Airtime: {r['airtime']*1e3:.2f} ms | CPU runtime: {r['runtime']:.2f} s")
                buf=io.BytesIO(); Image.fromarray(r['image']).save(buf,format='PNG'); st.download_button('Download recovered image',buf.getvalue(),'recovered.png','image/png')
        except (ValueError,OSError) as e: st.error(str(e))
elif page=='Performance laboratory':
    root=Path(__file__).parent/'ofdm_results'; paths=sorted(root.glob('*.csv'))
    if not paths: st.warning('Copy the notebook CSV exports into ofdm_results first.')
    else:
        path=st.selectbox('Saved experiment',paths,format_func=lambda x:x.stem.replace('_',' ').title()); df=pd.read_csv(path); st.dataframe(df); st.download_button('Download CSV',path.read_bytes(),path.name,'text/csv')
        numeric=df.select_dtypes(include='number').columns.tolist()
        if len(numeric)>1:
            x=st.selectbox('Horizontal axis',numeric); y=st.selectbox('Vertical axis',[v for v in numeric if v!=x]); fig,ax=plt.subplots(); groups=df.groupby('Strategy') if 'Strategy' in df else [('Saved experiment',df)]
            for name,g in groups: ax.plot(g[x],g[y],'o-',label=name)
            ax.set(xlabel=x,ylabel=y); ax.grid(); ax.legend(); st.pyplot(fig); plt.close(fig)
else:
    snr=st.slider('Configured waveform SNR (dB)',0,40,25); mod=m.select_modulation(snr); rate=m.N_DATA*np.log2(m.MOD_ORDERS[mod])*m.FS/(m.N_FFT+m.N_CP)/1e6
    metrics([('Selected modulation',mod),('Nominal uncoded rate',f'{rate:.1f} Mbps')]); st.caption('Heuristic thresholds using configured SNR, not receiver feedback.')
    if st.button('Test adaptive packet',type='primary'):
        try: packet_metrics(m.transmit_packet(np.random.default_rng(42).integers(0,2,1024),modulation=mod,snr_db=snr))
        except ValueError as e: st.error(f'Acquisition failed: {e}')
