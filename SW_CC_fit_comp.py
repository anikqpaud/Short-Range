import importlib
import SW_CC_fitting_imports
import SW_CC_imports
from SW_CC_imports import *
from SW_CC_fitting_imports import *

# Image paths
impath=get_impaths([1,2,3,4,5,6],"C:\\Users\\18434\\Documents\\CENPA\\Im_analysis\\run2\\im")

# Get image contours -- ranges chosen by hand
xr=[1500,1900]
yr=[100,1700]
all_cons=get_conts(impath,xrange=xr,yrange=yr,mask_level=103)

# Get image masks
all_img_masks=get_img_masks(all_cons, pend_method='row',at_method='col')

# Get contours in color and image sized (1600x400)
all_colored_cons=get_color_con_imgs(all_img_masks)

# Calculate cross corrs
cc_labels=[['p1','p2'], ['p2','p3'], ['p3','p4'], ['p4','p5'],['p5','p6'], ['p1','p6']]
all_y_ccs=get_ccs(cc_labels, all_colored_cons, direction=0,maxstep=10);
all_x_ccs=get_ccs(cc_labels, all_colored_cons, direction=1,maxstep=10);

# Comparing diff order fits for pend x
# # Nonlinear fits
pendx_abs5=big_fit_and_plot_resid(abs5poly_fit,all_x_ccs,obj='pend',resid=True, title="Abs 5 poly to pend x data")
pendy_abs5=big_fit_and_plot_resid(abs5poly_fit,all_y_ccs,obj='pend',resid=True, title="Abs 5 poly to pend y data")
atx_abs5=big_fit_and_plot_resid(abs5poly_fit,all_x_ccs,obj='at',resid=True, title="Abs 5 poly to attractor x data")
aty_abs5=big_fit_and_plot_resid(abs5poly_fit,all_y_ccs,obj='at',resid=True, title="Abs 5 poly to attractor y data")
#
# plt.show()

# Get minima
mins_px=get_mins(pendx_abs5)
print(mins_px)
mins_ax=get_mins(atx_abs5)
print(mins_ax)
mins_py=get_mins(pendy_abs5)
print(mins_py)
mins_ay=get_mins(aty_abs5)
print(mins_ay)

# Convert using scale factor calculated from pendulum width
sf=0.024268*10**3 #microns/pix
ypend=get_low_convert(mins_px,sf)
xpend=get_low_convert(mins_ax,sf)
yat=get_low_convert(mins_ay,sf)
xat=get_low_convert(mins_ax,sf)

# Calculating distances
labels=list(mins_px.keys())
cc_dists = []
cc_dists_noyat = []
for key in labels:
    y_pend=ypend[key]
    y_at=yat[key]
    x_pend=xpend[key]
    x_at=xat[key]
    dist=np.sqrt((y_at-y_pend)**2+(x_at-x_pend)**2)
    dist_noyat=np.sqrt((y_pend)**2+(x_at-x_pend)**2)
    print(dist)
    cc_dists.append(dist)
    cc_dists_noyat.append(dist_noyat)

actual_dists={'p1p2': 3, 'p2p3': 2, 'p3p4': 0, 'p4p5': 15,'p5p6':5,'p1p6': 25}
list(actual_dists.values())

plt.figure()
plt.plot(cc_dists,list(actual_dists.values()), 'o',label='yat')
plt.plot(cc_dists_noyat,list(actual_dists.values()), 'o', label='noyat')
plt.plot([0,1,2,25],[0,1,2,25],'--',label='reference slope of 1')
plt.title("CC vs. Micrometer distances")
plt.ylabel("Micrometer distances (\u03BCm)")
plt.xlabel("Cross correlation distances (\u03BCm)")
plt.legend()
plt.show()


# NOTE TO SELF ***** check that the minima function is accounting for the vertical shift parameter