import numpy as np
import astropy.units as u
import argparse
import time
import sys

from disputils import *
from pint.models.model_builder import get_model
from pint.simulation import make_fake_toas_fromtim, make_fake_toas_fromMJDs
from pint.logging import setup

_ = setup(level='ERROR')

if __name__ == '__main__':

    process_start = time.time()

    # Parser Arguments
    parser = argparse.ArgumentParser(description = f'Options to run SPNA on epoch-wise DMs')
    
    parser.add_argument(f'--psrname', required=True, 
                        help=f'Name of the pulsar')
    
    parser.add_argument(f'--parfile', required=True, 
                        help=f'Path to the pulsar timing ephermis file')
    
    parser.add_argument(f'--dmfile', required=True, 
                        help=f'Path to the epoch-wise DM time series file')
    
    parser.add_argument(f'--paramfile', required=True, 
                        help=f'Path to the parameter file')

    parser.add_argument(f'--narrowband', action=f'store_true', default=False, 
                        help=f'Whether DM time series is derived from sub-banded ToAs')

    parser.add_argument(f'--timfile', type=str, default=None, 
                        help=f'Path to the pulsar tim file (only for Wideband DMs)')
    
    parser.add_argument(f'--Nsamples', type=int, default=1000, 
                        help=f'Number of samples per walker to be used in emcee')
    
    parser.add_argument(f'--outdir', type=str, default=None, 
                        help=f'Path to the output directory')
    
    parser.add_argument(f'--sampler', type=str, default=f'emcee', 
                        help=f'Sampler to be used for estimating the posteriors (supported: emcee or pocomc)')

    parser.add_argument(f'--DMNharm', type=int, default=None, 
                        help=f'Number of harmonics for DM noise process')

    parser.add_argument(f'--SWNharm', type=int, default=None, 
                        help=f'Number of harmonics for SW noise process')

    parser.add_argument(f'--truthsfile', type=str, default=None, 
                        help=f'Path to the parameter injection file')

    parser.add_argument(f'--fref', type=float, default=1400, 
                        help=f'Reference chromatic frequency for transformations')

    parser.add_argument(f'--plotchains', action=f'store_true', default=False, 
                        help=f'Whether to plot the parameter chains')

    parser.add_argument(f'--psd', type=str, default=f'powerlaw', 
                        help=f'Power Spectral Density of the GP')

    parser.add_argument(f'--plot_realisations', action=f'store_true', default=False, 
                        help=f'Whether to plot the reconstructed noise realisations')

    parser.add_argument(f'--threshold', type=float, default=3.0, 
                        help=f'Threshold in units of sigma to construct distribution for realisations')

    parser.add_argument(f'--add_dms', action=f'store_true', default=False, 
                        help=f'Whether to plot the DM time series with realisations')

    parser.add_argument(f'--n_realisations', type=int, default=20, 
                        help=f'Number of realisations to be generated for the estimated parameters')

    parser.add_argument(f'--vectorise', action=f'store_true', default=False, 
                        help=f'Whether to vectorise the likelihood computations')

    parser.add_argument(f'--pool', action=f'store_true', default=False, 
                        help=f'Whether to use multiprocessing for computations')

    parser.add_argument(f'--fit_DMdet', action=f'store_true', default=False, 
                        help=f'Whether to fit for the deterministic DM process')

    parser.add_argument(f'--DMsineTref', type=float, default=None, 
                        help=f'Reference epoch to be used for fitting the deterministic DM sinusoid')

    args = parser.parse_args()

    # Adding functionality for frozen powerlaw parameters by modifying the DispParam class attributes
    # such that if pdist == frozen then the parameter will have a delta-function prior
    # Adding a better functionality in the parameter file to deal with free-spectrum process

    # Creating a DispPTA object to store the structure of the basis depending on the PSD
    # Current Phi matrix operation will be intensive due to the array-based basis structure extraction
    
    if args.outdir:
        outdir = args.outdir
        try: 
            os.system(f'mkdir -p {outdir}')
        except OSError: 
            outdir = os.getcwd()
            pass
    else:
        outdir = os.getcwd()
    
    chaindir = f'{outdir}/chains'
    try: os.system(f'mkdir -p {chaindir}')
    except OSError: 
        chaindir = outdir
        pass

    t, dms, dmerrs, flags = read_dmfile(args.dmfile, return_flags=True)
    Tspan = t[-1] - t[0]

    print(f'\nPulsar Name: {args.psrname}')
    plot_dmseries(t, dms, dmerrs, outdir, args.psrname)

    psrmodel = get_model(parfile=args.parfile, allow_tcb=True, allow_T2=True)

    try: Tref_dm = psrmodel.DMEPOCH.value*u.day.to(u.s)
    except AttributeError:
        print(f'\nThe DMEPOCH is not present in the timing model')
        print(f'\nThe process will terminate')
        sys.exit()

    try: Tref_sw = psrmodel.SWEPOCH.value*u.day.to(u.s)
    except Exception:
        print(f'\nThe SWEPOCH cannot be extracted from the timing model')
        print(f'\nSetting the SWEPOCH to be same as the DMEPOCH for {args.psrname}')
        Tref_sw = Tref_dm

    print(f'\nTime span of dataset = {Tspan*u.s.to(u.year):.2f} years')
    print(f'\nDM Reference Epoch = {Tref_dm*u.s.to(u.day)}')
    print(f'\nSW Reference Epoch = {Tref_sw*u.s.to(u.day)}')
    print(f'\nNumber of DMN harmonics = {args.DMNharm}')
    print(f'\nNumber of SWN harmonics = {args.SWNharm}')
    print(f'\nDM groups as per the DM time series: {np.unique(flags)}')

    if not args.narrowband and not args.timfile:
        print(f'\nA timfile must be provided for wideband DMs')
        print(f'\nThe process will terminate')
        sys.exit()
    else:
        if not args.narrowband:
            if os.path.isfile(args.timfile):
                print(f'\nGenerating ToAs using the tim file {args.timfile}')
                psrtoas = make_fake_toas_fromtim(args.timfile, model=psrmodel, 
                                                 add_noise=False, add_correlated_noise=False)
            else:
                print(f'\nThe tim file {args.timfile} does not exist')
                print(f'\nThe process will terminate')
                sys.exit()
        else:
            print(f'\nGenerating ToAs using MJDs from the DM time series')
            psrtoas = make_fake_toas_fromMJDs(t*u.s.to(u.day)*u.day, model=psrmodel, 
                                              add_noise=False, add_correlated_noise=False)
    
    params = get_DispParams(args.paramfile, flags)
    dispefacparams = np.array([param for param in params if param.is_white and 'EFAC' in param.name])
    dispequadparams = np.array([param for param in params if param.is_white and 'EQUAD' in param.name])
    if args.psd in ['powerlaw', 'free-spectrum', 'broken-powerlaw']:
        print(f'\nPSD of the Fourier-domain noise processes: {args.psd}')
        dmnparams = np.array([param for param in params if param.is_red and 'DM' in param.name])
        swnparams = np.array([param for param in params if param.is_red and 'SW' in param.name])
    else:
        raise NotImplementedError(f'\nCurrently only powerlaw, free-spectrum and broken powerlaw PSDs are supported')

    # Deterministic SW params
    swdetparams = [param for param in params if param.is_deterministic and 'NE_SW' in param.name]
    sworders = np.array([int(param.name.split('NE_SW')[-1]) if param.name.split('NE_SW')[-1] else 0 
                         for param in swdetparams])
    
    # DM JUMP params
    dmjumpparams = np.array([param for param in params if param.is_deterministic and 'JUMP' in param.name])

    # Deterministic DM params
    dmdetparams = [param for param in params if param.is_deterministic and 'DM' in param.name 
                   and not 'JUMP' in param.name]
    dmorders = np.array([int(param.name.split('DM')[-1]) if param.name.split('DM')[-1] else 0 
                         for param in dmdetparams])

    # DM sinusoid params
    dmsineampparams = [param for param in params if 'DMSINAMP' in param.name]
    dmsineperparams = [param for param in params if 'DMSINPER' in param.name]
    dmsinephparams = [param for param in params if 'DMSINPHI' in param.name]
    DMsineTref = args.DMsineTref
    
    if len(dmsineampparams):
        if len(dmsineperparams):
            if len(dmsinephparams):
                if not (len(dmsineampparams) == len(dmsineperparams) == len(dmsinephparams)):
                    print(f'\nThe number of DM sinusoid amplitude, period and phase parameters should be same')
                    print(f'\nThe process will terminate')
                    sys.exit()
                if args.DMsineTref:
                    DMsineTref = args.DMsineTref*u.d.to(u.s)
                else:
                    print(f'\nSince no reference epoch for DM sinusoid is provided, using DMEPOCH as the reference')
                    DMsineTref = Tref_dm
            else:
                print(f'\nNo DM sinusoid phase parameters provided')
                print(f'\nThe process will terminate')
                sys.exit()
        else:
            print(f'\nNo DM sinusoid period parameters provided')
            print(f'\nThe process will terminate')
            sys.exit()
    else:
        if len(dmsineperparams) or len(dmsinephparams):
            print(f'\nNo DM sinusoid amplitude parameters provided')
            print(f'\nThe process will terminate')
            sys.exit()
    
    fit_DM0, fit_DM1, fit_DM2 = False, False, False
    if args.fit_DMdet:
        if not len(dmdetparams):
            print(f'\nNo DM polynomial entries are present in the parameter file but the --fit_DMdet flag is set to {args.fit_DMdet}.')
            print(f'\nThe process will terminate')
            sys.exit()
        else:
            print(f'\nThe --fit_DMdet flag is set to {args.fit_DMdet} and DM polynomial entries are present in the parameter file.')
            print(f'\nIncluding DM polynomial model as a deterministic signal in the noise modeling')
            for param in dmdetparams:
                if param.name == 'DM0':
                    fit_DM0 = True
                elif param.name == 'DM1':
                    fit_DM1 = True
                    if not fit_DM0:
                        print(f'\nDM0 is not fitted but DM1 is trying to be fitted.')
                        print(f'\nThe process will termminate')
                        sys.exit()
                elif param.name == 'DM2':
                    fit_DM2 = True
                    if not fit_DM0:
                        print(f'\nDM0 is not fitted but DM1 is trying to be fitted.')
                        print(f'\nThe process will termminate')
                        sys.exit()
                    elif not fit_DM1:
                        print(f'\nDM1 is not fitted but DM2 is trying to be fitted.')
                        print(f'\nThe process will termminate')
                        sys.exit()
                else:
                    raise NotImplementedError(f'\nCurrently up to 2 orders can be fitted for deterministic DM process')
                    
            if fit_DM1 and not fit_DM2:
                print(f'\nWARNING: Fitting for DM1 but analytically marginalising DM2 may lead to inadequate covaraiance handling.')
                print(f'\nNOTE: A better way is to add DM2 in the parameter file and fit for all the derivatives simultaneously.')
                print(f'\nGoing ahead with fitting DM0 and DM1 with analytical marginalisation of DM2.')
    else:
        if len(dmdetparams):
            print(f'\nThe --fit_DMdet flag is set to {args.fit_DMdet} but the DM polynomial entries are present in the parameter file.')
            print(f'\nThe process will terminate')
            sys.exit()
                
    if args.vectorise and args.pool:
        print(f'\nCannot use multiprocessing along with vectorisation to perform computations')
        print(f'\nThe process will terminate')
        sys.exit()

    sample_noise(name=args.sampler, params=params, Nsamples=args.Nsamples, DMNharm=args.DMNharm, 
                 SWNharm=args.SWNharm, outdir=outdir, chaindir=chaindir, psrname=args.psrname, t=t, dms=dms, 
                 dmerrs=dmerrs, Tspan=Tspan, Tref_dm=Tref_dm, Tref_sw=Tref_sw, toas=psrtoas, 
                 flags=flags, timing_model=psrmodel, fref=args.fref*u.MHz, 
                 plotchains=args.plotchains, truthsfile=args.truthsfile, 
                 dispefacparams=dispefacparams, dispequadparams=dispequadparams, 
                 dmnparams=dmnparams, swnparams=swnparams, swdetparams=swdetparams, sworders=sworders, 
                 dmjumpparams=dmjumpparams, plot_generated_realisations=args.plot_realisations, 
                 threshold=args.threshold, add_dms=args.add_dms, n_realisations=args.n_realisations, 
                 vectorise=args.vectorise, use_pool=args.pool, psd=args.psd, dmdetparams=dmdetparams, 
                 dmorders=dmorders, fit_DMdet=args.fit_DMdet, fit_DM0=fit_DM0, fit_DM1=fit_DM1, fit_DM2=fit_DM2, 
                 dmsineampparams=dmsineampparams, dmsineperparams=dmsineperparams, dmsinephparams=dmsinephparams, 
                 DMsineTref=DMsineTref)
    
    process_finish = time.time()
    print(f'\nThe process took {(process_finish-process_start)/60:.2f} minutes to finish')
