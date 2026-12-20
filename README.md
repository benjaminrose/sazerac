# Supernova COsmology and Probability Estimation, SCOPE
# SupErnova Cosmology pRobability EstimaTion, SECRET
# SUPERnova CosmoLogy with bAyeSian eStimation, SUPERCLASS
# SuPernovA Cosmology Estimation, SPACE

built on pymc and arviz.

>>> scope = Scope(data, sn, cosmology)
>>> scope.sample()


## sntheory @dataclass

### attributes
- data variable names (to call data object),
- linear or step per variable. Default linear. 
- Population distribution per parameter (to go from observed to true)

### methods

### subclasses
- A few defaults - tripp, salt mass step, (subclasses with a default init)?

### examples
- sntheory(variables, standardization, population)
- sntheory.variables()
    - single or plural?
- sntheory.standardization('linear'), standardization(['linear', 'linear', 'step']) - not sure what arguments this would be. Return list of ?
    - should this be a setter? That way it's always a list internally?
- sntheory.population() - arguments to get specific variables only. Returns dictionary with keys matching data columns and values being pymc distributions. 

### v2 desires
v2 Something about nonlinear/cross terms coefficients

### questions
Where do I define the priors on the population distribution parameters?


## sndata @dataclass

### attributes
- Can take N sn/galaxy parameters, errors, and metadata (survey ID/name, Ia probability) - named columns (astropy table, DataFrame, xarray)/dictionary.

### methods
- can take a properly formatted file
- Combine/concatinate two data sets
- Can save a file

### examples
- sndata.data()
- sndata.load()
- sndata.save()
- data1 + data2

### v2 desires
v2 Can we uses z-distributions over value (photo-z)

### questions


## cosmology

### attributes
- Need to define what values to sample over
- Priors for the variables
- Need to be able to build astropy objects and us .distancemod(z) - astropy name? - internal

### methods

### subclasses
A few defaults: wCDM, plank wCDM 

### examples
- from reach.cosmology import wCDM, wwaCDM, LambdaCDM, cosmology
- init
- cosmology.distancemod(z)
    How does this update with new cosmology samples?

### v2 desires
v2? Alternatives that can be just checking for host-correlations and no cosmo rose2021. 

### questions


## unity/link/combine
### attributes
### methods
### examples
### v2 desires
### questions
Takes priors? Or are priors added earlier?

Save model (with and without data?)
Sample
Sample with checkpoints?
Easily save results
Easily be able to take a saved result and make plots
- Corner of some or all parameters
- posterior predictive plots
- Make model diagram

unity.sample(chains, ...)
   Options to also sample posterior and prior predictions
   ?return an arviz inference or add these as options?
   ?is the arviz object stored in the object? Likely depends on how save works. 
unity.save() - does this save just the results of samples or the whole object? - InferenceData can be a netcdf object. 




## Questions
What is arviz, xarray, astropy table?
Is there anything survey specific that I need?
How to check the Philips relationship/mass step and what not. 
