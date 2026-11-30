# `PSRDISP`: A novel dispersive noise modeling framework
A single-pulsar noise analysis package to model dispersive processes using high-precision epoch-wise Dispersion Measure time series.

Currently supported models:
1. DM Taylor series (up to second order) with analytical marginalisation
2. Deterministic model for SW Taylor series (up to second order)
3. DM noise: GP implementation with power-law kernel
4. SW noise: GP implementation with power-law kernel
5. White noise: up to epoch-wise quadrature variation to uncertainties for different backends

Further added processes:
1. Broken power-law kernel for GPs
2. Free-spectrum kernel for GPs
3. Deterministic process to model `JUMP` in DMs for a given backend
4. Deterministic process for DM Taylor series (up to second order) with partial marginalisation support

## Usage

```
python3 psrdisp.py --psrname PSR --parfile ./sample/sample.par --dmfile ./sample/sample.dms.txt
                   --paramfile ./sample/sample.pars.txt --timfile ./sample/sample.tim
                   --truthsfile ./sample/sample.truths.txt --outdir ./sample/ --sampler emcee
                   --Nsamples 1000 --DMNharm 100 --plotchains --plot_realisations --threshold 5.0
                   --add_dms --n_realisations 20 --psd powerlaw
```

In order to distribute the sampling load across multiple processors in parallel, use the `--pool` option. 
The default setting is to use all the available processors to sample the likelihood for optimal performance.
With the `pocomc` sampler, if the process is being executed on an MPI-enabled cluster, it will utilise the full parallelisation possible based on the given configuration in the job submission script.

In order to run the vectorised implementation of likelihood, use the `--vectorise` option. This gives a significant boost in computation time when using the `pocomc` sampler.
In order to run SPNA on a given DM time series without a tim file, use the `--narrowband` option.

### Adding the DM Taylor series model as deterministic signal
```
python3 psrdisp.py --psrname PSR --parfile ./sample/sample.par --dmfile ./sample/sample.dms.txt
                   --paramfile ./sample/sample.pars.txt --timfile ./sample/sample.tim
                   --truthsfile ./sample/sample.truths.txt --outdir ./sample/ --sampler emcee
                   --Nsamples 1000 --DMNharm 100 --plotchains --plot_realisations --threshold 5.0
                   --add_dms --n_realisations 20 --psd powerlaw --fit_DMdet
```
The parameter file should contain the parameters of the DM Taylor series model to be incorporated in the deterministic process. All derivatives up to the considered order must be included in the deterministic signal.
The `--fit_DMdet` argument is required to fit for the deterministic model along with the other processes.

NOTE: While the algorithm supports fitting `DM0` and `DM1` with `DM2` being analytically marginalised, it is not very robust in taking care of their high levels of correlations. Therefore, it is advisable to fit for all the derivatives if any one of them is being fitted.

## Citation
```
@ARTICLE{2027JHEAp..5500722D,
       author = {{Dwivedi}, Churchil and {Susobhanan}, Abhimanyu},
        title = "{PSRDISP: A novel approach to modeling dispersive processes in single-pulsar noise analysis using epoch-wise dispersion measures}",
      journal = {Journal of High Energy Astrophysics},
     keywords = {Pulsars, Interstellar medium, Pulsar timing arrays, Gravitational waves, Instrumentation and Methods for Astrophysics, High Energy Astrophysical Phenomena},
         year = 2027,
        month = jan,
       volume = {55},
          eid = {100722},
        pages = {100722},
          doi = {10.1016/j.jheap.2026.100722},
archivePrefix = {arXiv},
       eprint = {2607.12609},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2027JHEAp..5500722D},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Requirements
```
NUMPY
ASTROPY
PINT-PULSAR
MATPLOTLIB
SCIPY
EMCEE
CORNER
POCOMC
```
