"""Streamlit graphical interface.   Launch with:  agnpcomplab-gui   (or: streamlit run app.py)"""
import io, json
import numpy as np


def _main():
    import streamlit as st
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from agnpcomplab import zones, sem, pipeline
    from skimage import segmentation

    st.set_page_config(page_title='AgNP-CompLab', layout='wide')
    st.title('AgNP-CompLab')
    st.caption('Quantitative analysis of UV–Vis spectra, SEM images and inhibition-zone photographs')
    tab1, tab2, tab3 = st.tabs(['Inhibition zones', 'SEM morphometry', 'UV–Vis spectrum'])

    with tab1:
        f = st.file_uploader('Plate photograph (90 mm dish, 6 mm wells)', type=['jpg', 'jpeg', 'png'], key='plate')
        persp = st.checkbox('Perspective correction', value=True)
        nw = st.number_input('Number of wells', 1, 6, 2)
        seeds_txt = st.text_input('Optional well centres "x,y; x,y" (semi-automatic mode)', '')
        r0 = st.number_input('Edge search start (mm from well centre, 0 = auto)', 0.0, 30.0, 0.0)
        if f is not None:
            rgb = np.array(Image.open(f).convert('RGB'))
            seeds = [tuple(map(float, s.split(','))) for s in seeds_txt.split(';') if s.strip()] or None
            res, img, plate = zones.analyse_plate(rgb, n_wells=int(nw), seeds=seeds, r_start_mm=r0 or None, correct_perspective=persp)
            fig, ax = plt.subplots(figsize=(5, 5 * img.shape[0] / img.shape[1]), dpi=150)
            zones.draw(ax, img, plate, res); st.pyplot(fig)
            st.table([{'well': i + 1, 'status': w.status, 'zone (mm)': round(w.zone_d_mm, 1),
                       'IQR (mm)': f'{w.zone_d_iqr_mm[0]:.1f}–{w.zone_d_iqr_mm[1]:.1f}', 'contrast': round(w.contrast, 3)}
                      for i, w in enumerate(res.wells)])
            st.download_button('Download JSON', json.dumps(res.to_dict(), indent=1), 'zones.json')

    with tab2:
        f = st.file_uploader('SEM image', type=['png', 'tif', 'tiff', 'jpg'], key='sem')
        fov = st.number_input('Horizontal field of view (µm)', 0.01, 1000.0, 4.61)
        crop = st.number_input('Rows to keep (exclude data bar; 0 = all)', 0, 20000, 0)
        kind = st.radio('Objects', ['assemblies', 'subunits'], horizontal=True)
        mind = st.number_input('Minimum object size (nm)', 1.0, 5000.0, 150.0 if kind == 'assemblies' else 30.0)
        if f is not None:
            g = np.array(Image.open(f).convert('L')).astype(float)
            nm = sem.calibrate_from_fov(g.shape[1], fov)
            out = (sem.assemblies if kind == 'assemblies' else sem.subunits)(g, nm, min_d_nm=mind, crop_rows=crop or None)
            fig, ax = plt.subplots(figsize=(5, 5), dpi=150); ax.imshow(out['image'], cmap='gray')
            b = segmentation.find_boundaries(out['labels'], mode='inner'); ov = np.zeros((*b.shape, 4)); ov[b] = [1, .85, 0, 1]
            ax.imshow(ov); ax.set_axis_off(); st.pyplot(fig)
            st.json({'nm_per_px': nm, **sem.summarize(out['diameters_nm'])})
            if nm > 0:
                st.info(f'Pixel size {nm:.2f} nm. For reliable sizes, objects should span at least 8 px (≥ {8 * nm:.0f} nm).')

    with tab3:
        f = st.file_uploader('Spectrum CSV (wavelength_nm, absorbance)', type=['csv', 'txt'], key='uv')
        cn = st.number_input('Crystallite size from XRD (nm)', 2.0, 200.0, 24.0)
        if f is not None:
            wl, a = np.loadtxt(io.StringIO(f.getvalue().decode()), delimiter=',', skiprows=1, unpack=True)
            Vw, V4 = pipeline.spr_visibility(wl, a), pipeline.spr_visibility(wl, a, at_nm=420)
            st.metric('SPR visibility V (window max)', f'{Vw:.2f}'); st.metric('V at 420 nm', f'{V4:.2f}')
            with st.spinner('Comparing with porous-assembly models...'):
                st.json(pipeline.optical_assessment(V4, cn))


def launch():
    import os, subprocess, sys
    subprocess.call([sys.executable, '-m', 'streamlit', 'run', os.path.abspath(__file__)])


if __name__ == '__main__':
    _main()
