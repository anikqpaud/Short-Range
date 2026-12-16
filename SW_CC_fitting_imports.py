import numpy as np
from matplotlib import pyplot as plt
import scipy

def gauss_fit(xdata, ydata, plot=True):
    # Create empty matrix for transpose of x
    xT=[[0], [0],[0]]
    xT[0]=np.asarray(xdata)**2
    xT[1]=xdata
    xT[2]=np.ones(np.shape(xdata))

    # Get x by taking the transpose
    x=np.transpose(xT)
    xTx=np.linalg.inv(np.matmul(xT,x))

    # Check shape
    print(np.shape(xTx))     # S.B. 3x3
    xTy=np.matmul(xT, np.log(ydata))

    # Coeffs (S.B. 3x1)
    coef=np.matmul(xTx, xTy)
    a=coef[0]
    b=coef[1]
    c=coef[2]
    sol=np.exp(a*np.asarray(xdata)**2+b*np.asarray(xdata)+c)

    # Calculating residuals
    eps=np.log(ydata)-sol

    if plot:
        # Plot raw data
        fig,ax=plt.subplots()
        plt.plot(xdata, ydata, 'o', label="Raw data")

        # Plot fit
        plt.plot(xdata, sol, '-', label="Gaussian fit")

        # Gaussian test
        #plt.plot(xdata, np.exp(np.asarray([x*-1 for x in xdata])))
        ax.set_xlabel("shift")
        ax.set_ylabel("cross correlation")
        ax.legend()

    print(f"Coefficients: a={a}, b={b}, c={c}")
    return coef

def abs_poly5(x,a,b,c,d,e,f,g):
    return np.abs(a*x**5+b*x**4+c*x**3+d*x**2+e*x+f)+g

def abs_poly1(x,a,b,c):
    return np.abs(a*x+b)+c

def abs_fit(xdata,ydata,plot=True):
    """Non-linearly fits a set of data to a first order absolute value polynomial
    with a vertical shift parameter. """

    # Convert to float so fit works
    yfdata = np.asarray(ydata).copy().astype(np.float32)
    xfdata = np.asarray(xdata).copy().astype(np.float32)

    # find maximum
    mymax=np.amax(yfdata)

    # Offset data using max to put max at zero
    offy=yfdata-mymax

    # Take inverse
    invy = -1*offy      # check if this works

    # Lst squares nonlinear fit
    popt,pcov=scipy.optimize.curve_fit(abs_poly1, xfdata, invy, p0=[mymax,1,1])

    # Unpack fit params
    [a,b,c]=popt

    # Calculate new coefs
    final_coefs=[a, b,c]

    # Calculate residuals (same size as original data)
    eps=invy- (np.abs(a*xfdata+b)+c)

    # Calculate sol (plotting)
    dumx=np.linspace(min(xfdata), max(xfdata), 100)
    sol=np.abs(a*dumx+b)+c

    if plot:
        # Plot
        plt.plot(dumx, sol,'-',label='Fit')
        plt.plot(xfdata, invy,'o',label='Raw adjusted')
        plt.legend()

    return {"Outputs":[popt, pcov], "Sol": [dumx,sol], "Raw adjusted": [xfdata,invy], "Coefs": final_coefs, "Resids": [xfdata,eps]}

def abs5poly_fit(xdata,ydata,plot=True):
    """Nonlinearly fits a set of data to a 5th order absolute value
    polynomial with a vertical shift parameter."""

    # Convert to float so fit works
    yfdata = np.asarray(ydata).copy().astype(np.float32)
    xfdata = np.asarray(xdata).copy().astype(np.float32)

    # find maximulm
    mymax=np.amax(yfdata)

    # Offset data using max to put max at zero
    offy=yfdata-mymax

    # Take inverse
    invy = -1*offy      # check if this works

    # Lst squares nonlinear fit
    popt,pcov=scipy.optimize.curve_fit(abs_poly5, xfdata, invy, p0=[mymax,1,1,1,1,1,1])

    # Unpack fit params
    [a,b,c,d,e,f,g]=popt

    # Calculate residuals
    eps=invy-(np.abs(a*xfdata**5+b*xfdata**4+c*xfdata**3+d*xfdata**2+e*xfdata+f)+g)

    # Calculate sol
    dumx=np.linspace(min(xfdata), max(xfdata), 100)
    sol=np.abs(a*dumx**5+b*dumx**4+c*dumx**3+d*dumx**2+e*dumx+f)+g

    if plot:
        # Plot
        plt.plot(xfdata, sol,'-',label='Fit')
        plt.plot(xfdata, invy,'o',label='Raw')
        plt.legend()

    return {"Outputs":[popt, pcov], "Sol": [dumx,sol], "Raw adjusted": [xfdata,invy], "Coefs": popt, "Resids": [xfdata,eps]}

def abs5poly_linfit(xdata, ydata, plot=True):
    """Linearly fits a set of data to a 5th order absolute value polynomial."""
    # Convert to float so fit works
    yfdata = np.asarray(ydata).copy().astype(np.float32)
    xfdata = np.asarray(xdata).copy().astype(np.float32)

    # find maximulm
    mymax = np.amax(yfdata)

    # Offset data using max to put max at zero
    offy = yfdata - mymax

    # Take inverse
    invy = -1 * offy

    # Create empty matrix for transpose of x
    xT = [[0], [0], [0], [0], [0], [0]]
    xT[0] = np.asarray(xfdata) ** 5
    xT[1] = np.asarray(xfdata) ** 4
    xT[2] = np.asarray(xfdata) ** 3
    xT[3] = np.asarray(xfdata) ** 2
    xT[4] = np.asarray(xfdata)
    xT[5] = np.ones(np.shape(xfdata))

    # Get x by taking the transpose
    x = np.transpose(xT)
    xTx = np.linalg.inv(np.matmul(xT, x))

    # Check shape
    # print(np.shape(xTx))     # S.B. 4x4
    xTy = np.matmul(xT, invy)

    # Unpack coeffs (S.B. 3x1)
    coef = np.matmul(xTx, xTy)
    a = coef[0]
    b = coef[1]
    c = coef[2]
    d = coef[3]
    e = coef[4]
    f = coef[5]

    # Use dummyx to calculate sol for plotting clarity
    dumx = np.linspace(min(xfdata), max(xfdata), 100)
    sol = np.abs(a * dumx ** 5 + b * dumx ** 4 + c * dumx ** 3 + d * dumx ** 2 + e * dumx + f)

    # Calculate residuals
    eps = invy - np.abs(a * xT[0] + b * xT[1] + c * xT[2] + d * xT[3] + e * xT[4] + f * xT[5])

    if plot:
        # Plot raw data
        plt.plot(xfdata, yfdata, 'o', label="Raw")
        # Plot fit
        plt.plot(xfdata, sol, '-', label="Fit")
        plt.legend()

    return {"Sol": [dumx, sol], "Raw adjusted": [xfdata, invy], "Coefs": coef, "Resids": [xfdata, eps]}

def abs3poly_linfit(xdata, ydata, plot=True):
    """Linearly fits a set of data to a 3rd order absolute value polynomial."""
    # Convert to float so fit works
    yfdata = np.asarray(ydata).copy().astype(np.float32)
    xfdata = np.asarray(xdata).copy().astype(np.float32)

    # Find maximum
    mymax = np.amax(yfdata)

    # Offset data using max to put max at 0
    offy = yfdata - mymax

    # Take inverse
    invy = -1 * offy

    # Create empty matrix for transpose of x
    xT = [[0], [0], [0], [0]]
    xT[0] = np.asarray(xfdata) ** 3
    xT[1] = np.asarray(xfdata) ** 2
    xT[2] = np.asarray(xfdata)
    xT[3] = np.ones(np.shape(xfdata))

    # Get x by taking the transpose
    x = np.transpose(xT)
    xTx = np.linalg.inv(np.matmul(xT, x))

    # Check shape
    # print(np.shape(xTx))     # S.B. 4x4
    xTy = np.matmul(xT, invy)

    # Coeffs (S.B. 3x1)
    coef = np.matmul(xTx, xTy)
    a = coef[0]
    b = coef[1]
    c = coef[2]
    d = coef[3]

    # Calculating residuals
    eps = invy - np.abs(a * xT[0] + b * xT[1] + c * xT[2] + d * xT[3])

    # Calculate sol
    dumx = np.linspace(min(xfdata), max(xfdata), 100)
    sol = np.abs(a * dumx ** 3 + b * dumx ** 2 + c * dumx + d)

    if plot:
        # Plot raw data
        plt.plot(xfdata, yfdata, 'o', label="Raw")

        # Plot fit
        plt.plot(xfdata, sol, '-', label="Fit")
        plt.legend()

    return {"Sol": [dumx, sol], "Raw adjusted": [xfdata, invy], "Coefs": coef, "Resids": [xfdata, eps]}

def abs_linfit(xdata, ydata, plot=True):
    """Linearly fits a set of data to a first order absolute value polynomial (a*x+b). """

    # Convert to float so fit works
    yfdata = np.asarray(ydata).copy().astype(np.float32)
    xfdata = np.asarray(xdata).copy().astype(np.float32)

    # find maximum
    mymax = np.amax(yfdata)

    # Offset data using max to put max at zero
    offy = yfdata - mymax

    # Take inverse
    invy = -1 * offy

    # Create empty matrix for transpose of x
    xT = [[0], [0]]
    xT[0] = np.asarray(xfdata)
    xT[1] = np.ones(np.shape(xfdata))

    # Take tranpose for x
    x = np.transpose(xT)
    xTx = np.linalg.inv(np.matmul(xT, x))
    xTy = np.matmul(xT, invy)

    # Unpack coefs
    coef = np.matmul(xTx, xTy)
    a = coef[0]
    b = coef[1]

    # Calculate sol
    dumx = np.linspace(min(xfdata), max(xfdata), 100)
    sol = np.abs(a * dumx + b)

    # Calculate residuals
    eps = invy - np.abs(a * xT[0] + b * xT[1])

    if plot:
        # Plot raw data
        plt.plot(xfdata, yfdata, 'o', label="Raw")

        # Plot fit
        plt.plot(xfdata, sol, '-', label="Fit")
        plt.legend()

    return {"Sol": [dumx, sol], "Raw adjusted": [xfdata, invy], "Coefs": coef, "Resids": [xfdata, eps]}

def big_fit_and_plot_resid(fit_func,shift_cc_dict, obj, ncols=3, resid=False, title=None):
    """Given a fitting function and a dictionary of shifts and CCs, fit and plot each set
     of data, with the option to also plot residuals."""
    # Get keys
    labels=list(shift_cc_dict.keys())

    # Initiate dict for return
    all_fits = {key: 0 for key in labels}

    # Take length to establish size of subplots
    dict_len=len(shift_cc_dict)

    # Calculate quotient
    nrows=dict_len//ncols

    # Account for odd amounts of data
    if dict_len%2==0:  #even
        even=True
    else:
        even=False
        nrows +=1

    # Initialize plot structure
    # For residuals, need to double the number of rows
    if resid:
        fig, ax=plt.subplots(nrows*2,ncols,sharex='col',sharey='row',figsize=(12,6),height_ratios=[0.75,0.25,0.75,0.25])
        plt.subplots_adjust(hspace=0.3)
        fig.suptitle(f"{title}")
    else:
        fig, ax=plt.subplots(nrows,ncols,sharex=True,figsize=(12,6))

    # Iterate over data for fitting and plotting
    for i,key in enumerate(labels):
        # Set row/column index
        row_ind=i//ncols
        col_ind=i%ncols

        # Unpack data
        xdata=shift_cc_dict[key][obj][0]
        ydata=shift_cc_dict[key][obj][1]

        # Fit data
        outdict=fit_func(xdata,ydata, plot=False)

        # Add fit params to return dict
        all_fits[key]=outdict["Coefs"]

        # Unpack for plotting
        rawdata=outdict["Raw adjusted"]
        sol=outdict["Sol"]
        eps=outdict["Resids"]

        # Plotting
        if resid:       # Need to alternate data plots and residual plots
            # Adj data and fit
            ax[row_ind*2][col_ind].plot(rawdata[0],rawdata[1], 'o',label='Raw adjusted',markersize=2)
            ax[row_ind*2][col_ind].plot(sol[0],sol[1], '-',label='Fit',markersize=0.5)
            ax[row_ind*2][col_ind].set_title(key)
            ax[row_ind*2][col_ind].legend()

            # Residuals
            ax[row_ind*2+1][col_ind].plot(eps[0], eps[1], 'o',markersize=1)
            ax[row_ind*2+1][col_ind].axhline(y=0, linestyle='--', color='grey',alpha=0.2)

        else:
            # Adj data and fit
            ax[row_ind][col_ind].plot(rawdata[0],rawdata[1], 'o',label='Raw adjusted',markersize=2)
            ax[row_ind][col_ind].plot(sol[0],sol[1], '-',label='Fit',markersize=2)
            ax[row_ind][col_ind].set_title(key)
            ax[row_ind][col_ind].legend()

    return all_fits

def lin_regress(tdata, ydata, plot=True, resid=False, raw=False, labels=0):
    """Given a set of data, linearly fit a regression."""
    # Initialize empty matrix for x transpose
    xT=[[0], [0]]
    xT[0]=tdata
    xT[1]=np.ones(np.shape(tdata))

    # Calculate coefs
    x=np.transpose(xT)
    xTxn1=np.linalg.inv(np.matmul(xT,x))
    xTy=np.matmul(xT, ydata)

    # Get coefs matrix
    omega=np.matmul(xTxn1, xTy)
    m=omega[0]
    b=omega[1]
    sol= m * np.asarray(tdata) + b

    # Calculating residuals
    eps= ydata - sol

    # Unpack labels
    if labels!= 0:
        [xlabel, ylabel]=labels
    else:
        xlabel=" "
        ylabel=" "

    if plot:
        if resid:
            # Plot raw data
            fig1, ax1 = plt.subplots(figsize=(7,5))
            if raw:
                ax1.plot(tdata, ydata, 'o', markersize=5, alpha=0.5, label='raw data')
                ax1.legend()

            # Plot fit
            ax1.plot(tdata, sol, '-', label='fit')
            ax1.set_xlabel(xlabel)
            ax1.set_ylabel(ylabel)

            # Plot residuals
            # Figure setup
            fig2, ax2 = plt.subplots(nrows=1, ncols=1, figsize=(7,2))
            fig2.subplots_adjust(wspace=0.05)

            # Plot scatter
            ax2.plot(tdata, eps, 'o', markersize=2)
            ax2.set_ylabel(r"$y-\widetilde{y}$")
            ax2.hlines(0, xmin=np.min(tdata), xmax=np.max(tdata), colors='tab:gray', linestyles='dashed')

            # # Plot histogram
            # ax3.hist(eps, orientation='horizontal', bins=50)
            # ax3.set_xscale('log')
            # ax3.set_xlabel("Counts")

        else:
            # Plot just the fit, no residuals
            plt.figure(figsize=(16,5))
            plt.plot(tdata, sol, '-', label='fit')

            # Plot raw data
            if raw:
                plt.plot(tdata, ydata, 'o', markersize=1, label='raw data')
                plt.legend()

    print(f'Coefs: m={m:.2f}, b={b:.2f}')

    return {"Coefficients": [m,b], "Fit": [tdata, sol], "Residuals": eps}