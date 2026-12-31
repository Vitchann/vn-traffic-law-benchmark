"""Reproduce all figures. pip install matplotlib. No experiment scores invented."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'assets'
m=json.loads((ROOT/'dataset'/'split_manifest.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.facecolor':'white','axes.titleweight':'bold'})
navy='#193349'; teal='#187B85'; amber='#B07A30'; light='#EAF1F3'; grey='#586C79'; border='#A3B6C2'; ink='#183143'
def save(fig,name):
    for ext in ('png','svg'): fig.savefig(A/f'{name}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13.5,4.3),gridspec_kw={'width_ratios':[1.05,1.0,1.25]})
fig.subplots_adjust(left=.06,right=.98,top=.76,bottom=.19,wspace=.48)
fig.text(.05,.95,'VNTLQA | Hồ sơ dữ liệu',fontweight='bold',fontsize=20,color=navy)
fig.text(.05,.87,'1.699 câu hỏi–đáp · 2007–2026 · thống kê tại thời điểm đóng băng v3',color=grey,fontsize=11)
def bar(ax, labels, nums, colors, title):
    y=range(len(nums)); ax.barh(list(y),nums,color=colors,height=.46)
    ax.set_yticks(list(y),labels,fontsize=10); ax.invert_yaxis(); ax.set_title(title,loc='left',color=navy,pad=16)
    ax.spines[['left','bottom']].set_visible(False); ax.tick_params(axis='both',length=0);ax.set_xticks([]);ax.set_xlim(0,max(nums)*1.32)
    for i,n in enumerate(nums): ax.text(n+max(nums)*.035,i,f'{n:,}'.replace(',','.'),va='center',fontsize=12,fontweight='bold',color=ink)
bar(axes[0],['Trước 2025','Từ 2025'],[m['period_counts']['before_2025'],m['period_counts']['from_2025']],[navy,teal],'A  Ngày đăng')
bar(axes[1],['TVPL','PBGDPL'],[m['source_counts']['thuvienphapluat.vn'],m['source_counts']['pbgdpl.gov.vn']],[navy,teal],'B  Nguồn')
bar(axes[2],['Dev','Validation','Test'],[50,50,1599],[teal,teal,navy],'C  Phân tập')
fig.text(.05,.055,'Nguồn: vntlqa.csv + vntlqa_metadata.csv. Ngày đăng không xác nhận phiên bản luật áp dụng.',color=grey,fontsize=9)
save(fig,'01_dataset_profile')
def canvas(title,sub):
    fig,ax=plt.subplots(figsize=(12.2,6.6));fig.subplots_adjust(left=.035,right=.965,top=.84,bottom=.045)
    ax.set_xlim(0,12);ax.set_ylim(0,6.5);ax.axis('off')
    fig.text(.04,.94,title,fontsize=20,fontweight='bold',color=navy)
    fig.text(.04,.875,sub,fontsize=10.5,color=grey)
    return fig,ax
def box(ax,x,y,w,h,title,body='',color=navy,fill=light):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.13',linewidth=1.3,edgecolor=color,facecolor=fill))
    ax.text(x+.17,y+h-.24,title,color=color,fontweight='bold',fontsize=11,va='top')
    if body: ax.text(x+.17,y+h-.68,body,color=ink,fontsize=10,va='top',linespacing=1.4)
def arrow(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,color=grey,lw=1.35,shrinkA=2,shrinkB=2))
fig,ax=canvas('Bốn điều kiện thực nghiệm','Cùng câu hỏi và cấu hình sinh; các điều kiện chỉ bổ sung thông tin đã xác định.')
box(ax,.15,4.42,3.0,1.55,'Dữ liệu gốc','Câu hỏi nguyên văn\nKhông cung cấp đáp án',navy)
box(ax,4.10,4.42,3.25,1.55,'E1  Direct','Yêu cầu trả lời chung\nĐường cơ sở',navy)
box(ax,8.4,4.42,3.35,1.55,'E2  IRAC','E1 + cấu trúc lập luận\nSo sánh: E2 − E1',teal)
arrow(ax,3.15,5.18,4.10,5.18);arrow(ax,7.35,5.18,8.4,5.18)
box(ax,.15,2.02,3.0,1.57,'Temporal gold','Mốc + văn bản hiệu lực\nHai lượt rà soát',amber,'#FBF5EA')
box(ax,4.10,2.02,3.25,1.57,'E3  Temporal','E1 + mốc đã xác minh\nSo sánh: E3 − E1',teal)
box(ax,8.4,2.02,3.35,1.57,'E4  Oracle evidence','E3 + trích đoạn luật đúng\nSo sánh: E4 − E3',teal)
arrow(ax,3.15,2.8,4.1,2.8);arrow(ax,7.35,2.8,8.4,2.8);arrow(ax,5.72,4.42,5.72,3.59)
ax.text(.15,1.46,'E1/E2: 1.599 câu test   |   E3/E4: subset đã được phê duyệt; ghép cặp cùng ID',fontsize=12,fontweight='bold',color=navy)
ax.text(.15,.87,'Phân tích: nội dung · căn cứ · lập luận · thời điểm (gold) · coverage · chi phí suy luận',fontsize=10.5,color=grey)
ax.text(.15,.34,'Thiết kế dự kiến; E4 không phải RAG. Chưa phải kết quả thực nghiệm.',fontsize=10,color=grey)
save(fig,'02_experimental_design')
fig,ax=canvas('Quy trình đánh giá và hiệu chuẩn','Tách đánh giá tham chiếu công bố khỏi xác minh tính đúng luật theo thời điểm.')
box(ax,.15,4.65,11.60,1.50,'Cùng đầu vào đánh giá (ẩn tên generator)','Câu hỏi + prediction  |  Silver: QA công bố  |  Gold: mốc và evidence\nRule signals (chỉ judge rule-aided): số hiệu + điều, số tiền rõ, ROUGE-L',navy)
box(ax,.15,2.56,3.45,1.45,'Judge A · GPT-OSS','Rubric K / P / C / R\nPlain hoặc rule-aided',teal)
box(ax,4.27,2.56,3.45,1.45,'Judge B · Aya','Rubric giống Judge A\nChấm độc lập',teal)
box(ax,8.37,2.56,3.38,1.45,'Người rà soát','2 người độc lập\nNgười 3 phân xử',amber,'#FBF5EA')
for x in (1.87,5.99,10.06): arrow(ax,x,4.65,x,4.01)
box(ax,.15,.28,7.57,1.38,'Đồng thuận và phân tích lỗi','Bất đồng → review; null giữ nguyên; báo cáo mẫu số',navy)
box(ax,8.37,.28,3.38,1.38,'Hiệu chuẩn','Dev → validation → test\nKappa / MAE / agreement',navy)
arrow(ax,1.86,2.56,1.86,1.66);arrow(ax,6.0,2.56,6.0,1.66);arrow(ax,10.05,2.56,10.05,1.66);arrow(ax,7.72,.97,8.37,.97)
save(fig,'03_evaluation_protocol')
print('Generated 3 PNG + 3 SVG')
