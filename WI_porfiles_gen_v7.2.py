import io
import os
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="WI Profile Generator", layout="wide")

def profile_gen(input_df, start_date, end_date, n_oe, s_oe):
    full_date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    final_base_profiles = []
    final_event_profiles = []
    input_df = input_df.sort_values(['WELL_NAME', 'DATE'])

    # Generate base profiles for all wells over full date range
    for well, group in input_df.groupby('WELL_NAME'):
        group = group.reset_index(drop=True)
        base_row = group[group['EVENT_CLASS'] == 'BASE']
        if not base_row.empty:
            row = base_row.iloc[0]
            days = np.arange(len(full_date_range))
            decline = row['DECLINE']
            
            # ==========================================
            # DECLINE CALCULATION OPTIONS (BASE PROFILE)
            # ==========================================
            # --- Option 1: Continuous / Exponential Decline (Current) ---
            decline_rate = decline / 365
            # rates = row['WELL_CAP'] * np.exp(-decline_rate * days)
            
            # --- Option 2: Effective Annual Decline ---
            rates = row['WELL_CAP'] * ((1 - decline) ** (days / 365))
            # ==========================================

            base_df = pd.DataFrame({
                'WELL_NAME': well,
                'DATE': full_date_range,
                'RMT_TARG': row['RMT_TARG'],
                'WELL_CAP': rates,
                'EVENT_CLASS': 'BASE',
                'Location': row['Location']
            })
            final_base_profiles.append(base_df)

    base_profile_df = pd.concat(final_base_profiles, ignore_index=True)

    # ORIGINAL reset base logic: update EVENT_CLASS to 'BASE' at year boundary for wells with new events
    non_base = input_df[input_df['EVENT_CLASS'] != 'BASE'][['WELL_NAME', 'DATE']].copy()
    non_base['year'] = non_base['DATE'].dt.year

    for well, grp in non_base.groupby('WELL_NAME'):
        prev_years = grp['year'].unique()
        for yr in prev_years:
            ny = yr + 1
            if ny < pd.to_datetime(start_date).year or ny > pd.to_datetime(end_date).year:
                continue
            mask = (base_profile_df['WELL_NAME'] == well) & (base_profile_df['DATE'].dt.year == ny)
            new_starts = non_base[(non_base['WELL_NAME'] == well) & (non_base['year'] == ny)]['DATE']
            if not new_starts.empty:
                first_new = new_starts.min()
                mask &= (base_profile_df['DATE'] < first_new)
            base_profile_df.loc[mask, 'EVENT_CLASS'] = 'BASE'

    # Process non-base events as before
    for well, group in input_df.groupby('WELL_NAME'):
        group = group.reset_index(drop=True)
        prior_values = {}
        non_base_group = group[group['EVENT_CLASS'] != 'BASE']
        
        for i in range(len(non_base_group)):
            row = non_base_group.iloc[i]
            event_start = row['DATE']
            
            # --- CORRECTED LOGIC (NWD + RWO overlap) ---
            event_end = end_date
            for j in range(i + 1, len(non_base_group)):
                next_row = non_base_group.iloc[j]
                if row['EVENT_CLASS'] == 'NWD' and next_row['EVENT_CLASS'] == 'RWO':
                    continue # Skip cutting off NWD so it runs alongside RWO
                event_end = next_row['DATE'] - pd.Timedelta(days=1)
                break
            # -------------------------------------------
            
            event_range = pd.date_range(start=event_start, end=event_end, freq='D')

            cap = row['WELL_CAP'] if pd.notna(row['WELL_CAP']) else prior_values.get('WELL_CAP', 0)
            decline = row['DECLINE'] if pd.notna(row['DECLINE']) else prior_values.get('DECLINE', 0)
            target = row['RMT_TARG'] if pd.notna(row['RMT_TARG']) else prior_values.get('RMT_TARG', 0)
            loc = row['Location'] if pd.notna(row['Location']) else prior_values.get('Location', 'UNKNOWN')

            prior_values.update({'WELL_CAP': cap, 'DECLINE': decline, 'RMT_TARG': target, 'Location': loc})
            days = np.arange(len(event_range))
            
            # ==========================================
            # DECLINE CALCULATION OPTIONS (EVENT PROFILE)
            # ==========================================
            # --- Option 1: Continuous / Exponential Decline (Current) ---
            decline_rate = decline / 365 if decline else 0
            rates = cap * np.exp(-decline_rate * days)
            
            # --- Option 2: Effective Annual Decline ---
            # decline_rate = decline if decline else 0
            # rates = cap * ((1 - decline_rate) ** (days / 365))
            # ==========================================

            event_df = pd.DataFrame({
                'WELL_NAME': well,
                'DATE': event_range,
                'RMT_TARG': target,
                'WELL_CAP': rates,
                'EVENT_CLASS': row['EVENT_CLASS'],
                'Location': loc
            })
            final_event_profiles.append(event_df)

    output_df = pd.concat([base_profile_df] + final_event_profiles, ignore_index=True)

    output_df['RMT_OE'] = np.where(
        output_df['Location'] == 'North',
        output_df['RMT_TARG'] / n_oe,
        output_df['RMT_TARG'] / s_oe
    )
    output_df['AGREED_TARG'] = output_df[['RMT_OE', 'WELL_CAP']].min(axis=1)
    # output_df.loc[~output_df['EVENT_CLASS'].isin(['PIC', 'NWD', 'BASE']), ['RMT_TARG', 'RMT_OE']] = np.nan

    # Repeat year boundary logic for output_df (non-base events again)
    non_base = input_df[input_df['EVENT_CLASS'] != 'BASE'][['WELL_NAME', 'DATE']].copy()
    non_base['year'] = non_base['DATE'].dt.year

    for well, grp in non_base.groupby('WELL_NAME'):
        prev_years = grp['year'].unique()
        for yr in prev_years:
            ny = yr + 1
            if ny < pd.to_datetime(start_date).year or ny > pd.to_datetime(end_date).year:
                continue
            mask = (output_df['WELL_NAME'] == well) & (output_df['DATE'].dt.year == ny)
            new_starts = non_base[(non_base['WELL_NAME'] == well) & (non_base['year'] == ny)]['DATE']
            if not new_starts.empty:
                first_new = new_starts.min()
                mask &= (output_df['DATE'] < first_new)
            output_df.loc[mask, 'EVENT_CLASS'] = 'BASE'

    return output_df

def generate_cap_profile(input_df, st_date, en_date):
    input_df['DATE'] = pd.to_datetime(input_df['DATE'])
    st_date = pd.to_datetime(st_date)
    en_date = pd.to_datetime(en_date)
    full_dates = pd.date_range(st_date, en_date, freq='D')
    fac_combos = input_df[['FAC_NAME']].drop_duplicates()
    base = fac_combos.merge(pd.DataFrame({'DATE': full_dates}), how='cross')
    cap_history = input_df[['FAC_NAME', 'DATE', 'CAP', 'OE']].sort_values(['FAC_NAME', 'DATE'])
    cap_history['OE'] = cap_history['OE'] * cap_history['CAP']
    cap_history = cap_history.rename(columns={"OE": "CAP-OE"})
    merged = pd.merge(base, cap_history, on=['FAC_NAME', 'DATE'], how='left')
    merged[['CAP', 'CAP-OE']] = merged.groupby(['FAC_NAME'])[['CAP', 'CAP-OE']].ffill()
    return merged[['FAC_NAME', 'DATE', 'CAP', 'CAP-OE']]


def run_model(workbook, start_date, end_date, noe, soe):
    sheets = pd.read_excel(workbook, sheet_name=None, engine="openpyxl")
    required = {"FACILITIES", "INJ_RATES", "INJ_EVENTS", "MAPPING_SHEET"}
    missing = required - set(sheets)
    if missing:
        raise ValueError("Missing sheets: " + ", ".join(sorted(missing)))
    fac_df, inj_df, evn_df, mpg_df = (sheets[s].copy() for s in ["FACILITIES", "INJ_RATES", "INJ_EVENTS", "MAPPING_SHEET"])
    for name, frame, cols in [
        ("FACILITIES",fac_df,["FAC_NAME","DATE","CAP","OE"]),
        ("INJ_RATES",inj_df,["WELL_NAME","WELL_CAP","DECLINE","RMT_TARG"]),
        ("INJ_EVENTS",evn_df,["WELL_NAME","DATE","EVENT_CLASS","WELL_CAP","DECLINE","RMT_TARG"]),
        ("MAPPING_SHEET",mpg_df,["WELL_NAME","Location","Reservoir"]),
    ]:
        absent=set(cols)-set(frame.columns)
        if absent: raise ValueError(f"{name}: missing columns {', '.join(sorted(absent))}")
    if mpg_df.WELL_NAME.duplicated().any():
        raise ValueError("MAPPING_SHEET contains duplicate WELL_NAME values; fix before running to avoid duplicated rates.")
    if inj_df.empty:
        raise ValueError("INJ_RATES is empty; at least one base well is required.")
    inj_df['DATE'] = pd.Timestamp(start_date)
    mod_df = pd.concat([inj_df, evn_df], ignore_index=True)
    mod_df['EVENT_CLASS'] = mod_df['EVENT_CLASS'].fillna('BASE')
    mod_df['DATE'] = pd.to_datetime(mod_df['DATE'], errors='coerce')
    if mod_df.DATE.isna().any(): raise ValueError("Invalid or missing DATE in injection events.")
    for col in ['WELL_CAP','DECLINE','RMT_TARG']:
        mod_df[col] = pd.to_numeric(mod_df[col], errors='coerce')
    mod_df = mod_df.merge(mpg_df[['WELL_NAME','Location']], on='WELL_NAME', how='left')
    mod_df = mod_df.sort_values(['WELL_NAME','DATE'])
    mod_df['RMT_TARG'] = mod_df.groupby('WELL_NAME')['RMT_TARG'].ffill()
    fac_df['DATE'] = pd.to_datetime(fac_df['DATE'], errors='coerce').fillna(pd.Timestamp(start_date))
    for col in ['CAP','OE']:
        fac_df[col] = pd.to_numeric(fac_df[col], errors='coerce')
    profile = profile_gen(mod_df, pd.Timestamp(start_date), pd.Timestamp(end_date), noe, soe)
    facilities = generate_cap_profile(fac_df, pd.Timestamp(start_date), pd.Timestamp(end_date))
    profile = profile.loc[profile.DATE.between(pd.Timestamp(start_date), pd.Timestamp(end_date))].copy()
    pivot = profile.groupby(['DATE','EVENT_CLASS'],dropna=False)[['RMT_TARG','RMT_OE','AGREED_TARG']].sum().reset_index()
    names={'AGREED_TARG':'AGREED','RMT_TARG':'RMT_TARG','RMT_OE':'RMT_OE'}
    wide=[]
    for col,suffix in names.items():
        p=profile.groupby(['DATE','EVENT_CLASS'])[col].sum().unstack(fill_value=0)
        p.columns=[f'{c}_{suffix}' for c in p.columns]
        wide.append(p)
    combined=pd.concat(wide,axis=1).fillna(0).sort_index().reset_index()
    profile['YEAR']=profile.DATE.dt.year
    annual=[]
    for year in sorted(profile.YEAR.unique()):
        for label in ['BASE']:
            a=profile[(profile.YEAR==year)&(profile.EVENT_CLASS==label)].groupby('WELL_NAME')[['RMT_TARG','WELL_CAP','AGREED_TARG']].mean()
            a.columns=[f'AVG_{c}_{year}' for c in a.columns]
            annual.append(a)
    if annual:
        annual_base=pd.concat(annual,axis=1).reset_index()
    else:
        annual_base=pd.DataFrame(columns=['WELL_NAME'])
    by_res=profile.merge(mpg_df[['WELL_NAME','Reservoir']],on='WELL_NAME',how='left').groupby(['DATE','EVENT_CLASS','Reservoir'],dropna=False)[['RMT_TARG','RMT_OE','AGREED_TARG']].sum().reset_index()
    years='_'.join(str(y) for y in sorted(profile.YEAR.unique()))
    exports={
        'profile.csv':profile.drop(columns='YEAR').fillna(0),
        'facilities.csv':facilities.fillna(0),
        'mapping.csv':mpg_df.fillna(0),
        'pivot_summary.csv':pivot,
        'pivot_daily_agreed_rmt_rmt_oe.csv':combined,
        f'RMT_Target_Base_{years}_Averages.csv':annual_base,
        'pivot_summary_by_reservoir.csv':by_res,
    }
    return exports, profile

def csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8-sig')

def zip_bytes(exports):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name,df in exports.items(): z.writestr(name,csv_bytes(df))
    return output.getvalue()

st.title('Water Injection Profile Generator')
st.caption('Streamlit adaptation of WI_profiles_gen_v7.2.py | Daily well profiles, facilities, mapping and summary CSVs')
with st.sidebar:
    st.header('Inputs')
    upload=st.file_uploader('Browse input Excel workbook',type=['xlsx'])
    start=st.date_input('Start date',value=pd.Timestamp('2026-11-01').date())
    end=st.date_input('End date',value=pd.Timestamp('2027-12-31').date())
    noe=st.number_input('North OE factor',min_value=0.001,max_value=10.0,value=0.86,step=0.01)
    soe=st.number_input('South OE factor',min_value=0.001,max_value=10.0,value=0.86,step=0.01)
    st.header('Export destination')
    destination=st.text_input('Local or synced folder path',placeholder=r'C:\Users\YourName\OneDrive - ROO\WI_Exports')
    st.caption('Paste a local/synced folder path, not an https SharePoint link. On Streamlit Cloud, paths refer to the server, not your PC.')
    save_to_folder=st.checkbox('Also save CSV files to this folder',value=False)
    run=st.button('Run profiles',type='primary',use_container_width=True)

if run:
    if upload is None: st.error('Please browse and select an Excel workbook.')
    elif start>end: st.error('Start date must be on or before end date.')
    elif save_to_folder and not destination.strip(): st.error('Enter an export folder path or untick the save option.')
    elif save_to_folder and (destination.strip().startswith(('http://','https://'))):
        st.error('A web URL is not a writable folder. Use a locally synced OneDrive/SharePoint folder path, or download the ZIP.')
    else:
        try:
            with st.spinner('Generating daily profiles and exports...'):
                exports,profile=run_model(upload,start,end,noe,soe)
                saved=None
                if save_to_folder:
                    folder=Path(os.path.expandvars(os.path.expanduser(destination.strip().strip('"'))))
                    folder.mkdir(parents=True,exist_ok=True)
                    for name,df in exports.items(): (folder/name).write_bytes(csv_bytes(df))
                    saved=str(folder)
                st.session_state['outputs']=(exports,profile,saved)
        except Exception as exc:
            st.error(f'Run failed: {exc}')
if 'outputs' in st.session_state:
    exports,profile,saved=st.session_state['outputs']
    st.success(f'Generated {len(exports)} CSV files. '+(f'Saved to: {saved}' if saved else 'Ready to download.'))
    a,b,c=st.columns(3)
    a.metric('Wells',profile.WELL_NAME.nunique())
    b.metric('Daily profile rows',f'{len(profile):,}')
    c.metric('CSV exports',len(exports))
    st.download_button('Download ALL CSVs (ZIP)',zip_bytes(exports),file_name='WI_profile_exports.zip',mime='application/zip',type='primary')
    st.subheader('Daily agreed target')
    daily=profile.groupby('DATE')['AGREED_TARG'].sum()
    st.line_chart(daily)
    st.subheader('Exports')
    for name,df in exports.items():
        with st.expander(f'{name} ({len(df):,} rows)'):
            st.download_button(f'Download {name}',csv_bytes(df),file_name=name,mime='text/csv',key='dl_'+name)
            st.dataframe(df.head(100),use_container_width=True)
