# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ----------------------------- #
#       PAGE / THEME / CSS      #
# ----------------------------- #
st.set_page_config(
    page_title="⚡ Energy EDA Dashboard (2000–2019)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* sát đỉnh, giảm padding để 6 chart lọt 1 trang */
.main .block-container{padding-top:.35rem; padding-bottom:.6rem;}
[data-testid="stAppViewContainer"]{
  background: radial-gradient(1100px 520px at 12% 8%, rgba(59,130,246,.10) 0, transparent 58%),
              radial-gradient(900px 420px at 88% 10%, rgba(139,92,246,.10) 0, transparent 55%),
              linear-gradient(135deg,#0c0c1e 0%,#1a1a2e 50%,#16213e 100%);
}
section[data-testid="stSidebar"]{
  background: linear-gradient(180deg,#151a2b 0%, #0e1321 100%);
  color:#e0e7ff; border-right:1px solid #1f2a44;
}
/* tiêu đề */
h1.title-hero{
  margin:.25rem 0 .35rem 0; text-align:center; font-weight:400; font-size:2.15rem;
  background:linear-gradient(90deg,#60a5fa,#a78bfa,#f472b6,#34d399);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  text-shadow:0 6px 28px rgba(0,0,0,.45);
}
/* badge lọc */
div.badge{
  margin:.2rem auto .8rem; padding:.45rem .9rem; max-width:1200px; border-radius:10px;
  color:#cddcff; background:rgba(13,18,32,.70); border:1px solid rgba(99,102,241,.25);
  font-size:.9rem;
}
/* thẻ chỉ số */
.card{
  background:linear-gradient(180deg,rgba(30,58,138,.45),rgba(2,6,23,.6));
  border:1px solid rgba(96,165,250,.25); border-radius:16px; padding:12px 16px; color:#e5edff;
  box-shadow:0 10px 30px rgba(2,6,23,.45);
}
.card h3{font-size:.92rem;margin:0 0 .25rem;color:#c7d2fe;font-weight:600;}
.card .val{font-size:1.45rem;font-weight:700;letter-spacing:.3px;color:#fff;}
/* khung biểu đồ */
.plot-wrap{
  background:linear-gradient(180deg,rgba(23,27,45,.85),rgba(15,20,35,.92));
  border:1px solid #2a3454; border-radius:18px; padding:10px 10px 2px; margin-bottom:10px;
  box-shadow:0 12px 32px rgba(0,0,0,.35);
}
.plot-wrap h4{margin:.15rem .2rem .1rem;color:#dbeafe;font-weight:600;}
/* đường kẻ mảnh */
hr.grad{height:2px;border:none;margin:.4rem auto .6rem;
  background:linear-gradient(90deg,transparent,#3b82f6,#8b5cf6,#ec4899,#10b981,transparent);
  border-radius:2px;}
.small{font-size:.85rem;color:#94a3b8;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='title-hero'>⚡ Energy EDA Dashboard (2000–2019)</h1>", unsafe_allow_html=True)

# ----------------------------- #
#           LOAD DATA           #
# ----------------------------- #
def try_read(paths):
    for p in paths:
        fp = Path(p)
        if fp.exists():
            return pd.read_csv(fp)
    raise FileNotFoundError(f"Không tìm thấy file trong: {paths}")

try:
    train_data = try_read(["train_2000_2019.csv","./data/train_2000_2019.csv"])
    viz_df     = try_read(["viz_df.csv","./data/viz_df.csv"])
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# Chuẩn hóa tên cột
if 'Tiêu thụ năng lượng (kWh/người)' not in viz_df.columns:
    viz_df = viz_df.rename(columns={
        'Primary energy consumption per capita (kWh/person)':'Tiêu thụ năng lượng (kWh/người)',
        'gdp_per_capita':'GDP bình quân đầu người ($)',
        'Renewable energy share in the total final energy consumption (%)':'Tỷ lệ năng lượng tái tạo (%)',
        'Value_co2_emissions_kt_by_country':'Phát thải CO2 (kt)',
    })

# Bổ sung nhóm thu nhập & khu vực nếu thiếu
if 'Nhóm thu nhập' not in viz_df.columns:
    med_gdp = viz_df.groupby('Entity', observed=False)['GDP bình quân đầu người ($)'].transform('median')
    viz_df['Nhóm thu nhập'] = pd.cut(med_gdp, bins=[0,3000,np.inf], labels=['Thấp','Cao'])
if 'Khu vực' not in viz_df.columns:
    brics = ['Brazil','Russia','India','China','South Africa']
    mena  = ['Algeria','Yemen','Saudi Arabia','Egypt','Iran','Iraq','Morocco','Tunisia']
    viz_df['Khu vực'] = viz_df['Entity'].apply(lambda x: 'BRICS' if x in brics else ('MENA' if x in mena else 'Khác'))

# ----------------------------- #
#            FILTERS            #
# ----------------------------- #
with st.sidebar:
    st.markdown("## Filters")
    years     = st.slider("Năm", 2000, 2019, (2000, 2019))
    regions   = st.multiselect("Khu vực", ['BRICS','MENA','Khác'], default=['BRICS','MENA','Khác'])
    incomes   = st.multiselect("Nhóm thu nhập", ['Thấp','Cao'], default=['Thấp','Cao'])
    all_countries = sorted(viz_df.loc[viz_df['Khu vực'].isin(regions),'Entity'].unique())
    countries = st.multiselect("Quốc gia", all_countries, default=[])

mask = (
    viz_df['Year'].between(*years) &
    viz_df['Khu vực'].isin(regions) &
    viz_df['Nhóm thu nhập'].isin(incomes)
)
vf = viz_df.loc[mask].copy()
if countries:  # lọc thêm theo quốc gia nếu chọn
    vf = vf[vf['Entity'].isin(countries)]

# ----------------------------- #
#           OVERVIEW            #
# ----------------------------- #
country_badge = f"{len(countries)} chọn" if countries else f"{vf['Entity'].nunique()} quốc gia"
st.markdown(
    f"<div class='badge'>Filtered Data: <b>{len(vf):,}</b> rows · Years: "
    f"<b>{years[0]}–{years[1]}</b> · Khu vực: <b>{', '.join(regions)}</b> · "
    f"Nhóm thu nhập: <b>{', '.join(incomes)}</b> · Quốc gia: <b>{country_badge}</b></div>",
    unsafe_allow_html=True,
)

c1,c2,c3,c4 = st.columns(4)
with c1:
    st.markdown(f"<div class='card'><h3>Kích thước dữ liệu</h3><div class='val'>{len(vf):,} rows</div></div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div class='card'><h3>Avg Tiêu thụ (kWh/người)</h3><div class='val'>{vf['Tiêu thụ năng lượng (kWh/người)'].mean():,.0f}</div></div>", unsafe_allow_html=True)
with c3:
    st.markdown(f"<div class='card'><h3>Avg Tỷ lệ tái tạo</h3><div class='val'>{vf['Tỷ lệ năng lượng tái tạo (%)'].mean():.1f}%</div></div>", unsafe_allow_html=True)
with c4:
    st.markdown(f"<div class='card'><h3>Total CO₂ (kt)</h3><div class='val'>{vf['Phát thải CO2 (kt)'].sum():,.0f} kt</div></div>", unsafe_allow_html=True)


st.markdown("<hr class='grad'>", unsafe_allow_html=True)

# ----------------------------- #
#              EDA              #
# ----------------------------- #

H = 320  # height cho mọi plot

r1c1, r1c2, r1c3 = st.columns(3)

# (1) Histogram
with r1c1:
    st.markdown("<div class='plot-wrap'><h4>Phân bố Tiêu thụ Năng lượng (kWh/người)</h4>", unsafe_allow_html=True)
    ser = vf['Tiêu thụ năng lượng (kWh/người)'].dropna()
    mean_v, med_v = ser.mean(), ser.median()
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=ser, nbinsx=40, name="Phân bố", marker_color="#86efac", opacity=0.9))
    fig_hist.add_vline(x=mean_v, line_dash="dash", line_color="#f43f5e", annotation_text=f"Mean {mean_v:,.0f}", annotation_position="top left")
    fig_hist.add_vline(x=med_v, line_color="#60a5fa", annotation_text=f"Median {med_v:,.0f}", annotation_position="top right")
    fig_hist.update_layout(template="plotly_dark", height=H, margin=dict(l=8,r=8,t=30,b=8),
                           xaxis_title="kWh/người", yaxis_title="Tần suất", showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# (2) Biểu đồ kết hợp cột đường
with r1c2:
    st.markdown("<div class='plot-wrap'><h4>Tiêu thụ theo Khu vực & Nhóm Thu nhập</h4>", unsafe_allow_html=True)
    bar_df = vf.groupby(['Year','Khu vực'], observed=False)['Tiêu thụ năng lượng (kWh/người)'].mean().reset_index()
    line_df = vf.groupby(['Year','Nhóm thu nhập'], observed=False)['Tiêu thụ năng lượng (kWh/người)'].mean().reset_index()
    fig_combo = go.Figure()
    for region, col in zip(['BRICS','MENA','Khác'], ['#60a5fa','#facc15','#34d399']):
        tmp = bar_df[bar_df['Khu vực']==region]
        fig_combo.add_trace(go.Bar(x=tmp['Year'], y=tmp['Tiêu thụ năng lượng (kWh/người)'], name=f"Khu vực {region}", marker_color=col, opacity=0.95))
    for inc, col in zip(['Thấp','Cao'], ['#22d3ee','#f43f5e']):
        tmp = line_df[line_df['Nhóm thu nhập']==inc]
        fig_combo.add_trace(go.Scatter(x=tmp['Year'], y=tmp['Tiêu thụ năng lượng (kWh/người)'], mode="lines+markers",
                                       line=dict(color=col, width=3), name=f"Nhóm thu nhập {inc}"))
    fig_combo.update_layout(template="plotly_dark", height=H, barmode="group",
                            margin=dict(l=8,r=8,t=30,b=8),
                            legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    st.plotly_chart(fig_combo, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# (3) Line chart
with r1c3:
    st.markdown("<div class='plot-wrap'><h4>Xu hướng Tiêu thụ & Tỷ lệ tái tạo</h4>", unsafe_allow_html=True)
    yearly_energy = vf.groupby('Year', observed=False)['Tiêu thụ năng lượng (kWh/người)'].mean().reset_index()
    yearly_renew  = vf.groupby('Year', observed=False)['Tỷ lệ năng lượng tái tạo (%)'].mean().reset_index()
    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    fig_trend.add_trace(go.Scatter(x=yearly_energy['Year'], y=yearly_energy['Tiêu thụ năng lượng (kWh/người)'],
                                   name="Tiêu thụ", line=dict(width=3, color="#22c55e")), secondary_y=False)
    fig_trend.add_trace(go.Scatter(x=yearly_renew['Year'], y=yearly_renew['Tỷ lệ năng lượng tái tạo (%)'],
                                   name="Tái tạo (%)", line=dict(width=3, dash="dash", color="#fb923c")), secondary_y=True)
    fig_trend.update_layout(template="plotly_dark", height=H, margin=dict(l=8,r=8,t=30,b=8),
                            legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    fig_trend.update_yaxes(title_text="kWh/người", secondary_y=False)
    fig_trend.update_yaxes(title_text="%", secondary_y=True)
    st.plotly_chart(fig_trend, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Hàng 2
r2c1, r2c2, r2c3 = st.columns(3)

# (4) Scatter Plot
with r2c1:
    st.markdown("<div class='plot-wrap'><h4>Tương quan giữa GDP vs Tiêu thụ Năng lượng </h4>", unsafe_allow_html=True)
    fig_scatter = px.scatter(
        vf, x='GDP bình quân đầu người ($)', y='Tiêu thụ năng lượng (kWh/người)',
        color='Khu vực', trendline='ols', height=H, template='plotly_dark'
    )
    fig_scatter.update_layout(margin=dict(l=8,r=8,t=30,b=8),
                              legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    fig_scatter.update_xaxes(title="GDP/người ($)", showgrid=True)
    fig_scatter.update_yaxes(title="kWh/người", showgrid=True)
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# (5) Boxplot theo khu vực
with r2c2:
    st.markdown("<div class='plot-wrap'><h4>Phân bố tiêu thụ Năng lượng theo Khu vực</h4>", unsafe_allow_html=True)
    order = ['BRICS','MENA','Khác']
    vf['Khu vực'] = pd.Categorical(vf['Khu vực'], categories=order, ordered=True)
    fig_box = px.box(vf, x='Khu vực', y='Tiêu thụ năng lượng (kWh/người)', color='Khu vực',
                     category_orders={'Khu vực': order}, points='outliers', height=H, template='plotly_dark')
    fig_box.update_traces(boxmean=True)
    fig_box.update_layout(margin=dict(l=8,r=8,t=30,b=8), showlegend=False)
    fig_box.update_yaxes(title="kWh/người", tickformat=",")
    st.plotly_chart(fig_box, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# (6) Heatmap tương quan
with r2c3:
    st.markdown("<div class='plot-wrap'><h4>Tương quan giữa Kinh tế - Năng lượng</h4>", unsafe_allow_html=True)
    rename = {
        'Year':'Năm',
        'GDP bình quân đầu người ($)':'GDP/người ($)',
        'Tỷ lệ năng lượng tái tạo (%)':'Tái tạo (%)',
        'Phát thải CO2 (kt)':'CO₂ (kt)',
        'Tiêu thụ năng lượng (kWh/người)':'Tiêu thụ (kWh/người)'
    }
    corr_df = vf.rename(columns=rename)[list(rename.values())].corr().round(2)
    fig_heat = px.imshow(corr_df, text_auto=True, color_continuous_scale='RdBu_r',
                         height=H, template='plotly_dark')
    fig_heat.update_layout(margin=dict(l=8,r=8,t=30,b=8), coloraxis_colorbar=dict(title="Corr"))
    st.plotly_chart(fig_heat, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='small' style='text-align:center; margin-top:.4rem;'>© 2025 · Energy EDA Dashboard · Streamlit by Group 6", unsafe_allow_html=True)
