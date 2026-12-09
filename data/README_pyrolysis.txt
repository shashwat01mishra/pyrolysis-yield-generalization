This README file was generated on 2026-06-15 by Hnin Yee Aye.
Last updated: 2026-06-15
---------------------------
GENERAL INFORMATION
---------------------------
1. Title of Dataset:
  Dataset for Mechanistic Machine Learning for Biomass Pyrolysis

2. DOI:
   https://doi.org/10.5281/zenodo.19205977

3. Contact information
   Name:        Hnin Yee Aye
   Institution: Department of Applied Electronics, Faculty of Electrical
                Engineering and Computer Science, Technical University of
                Ostrava, 17. listopadu 2172/15, Ostrava, 70800, Czech Republic
   Email:       hnin.yee.aye@vsb.cz
   ORCID:       https://orcid.org/0009-0003-7062-2251

4. Date of data collection: 2025-2026

5. Geographic location: Ostrava, Czech Republic

6. Description of dataset:
   Harmonized experimental dataset compiled from peer-reviewed fixed-bed
   non-catalytic fast pyrolysis literature. The dataset contains 1,057 rows
   and 17 columns covering biomass proximate analysis, ultimate analysis,
   lignocellulosic composition, reactor operating conditions, total bio-liquid
   yield, and water content of the condensate. After filtering for complete
   water content records, 413 samples are available for model training and
   validation.

   The dataset was used to develop and validate an interpretable machine-
   learning framework for predicting and optimizing organic oil yield from
   fixed-bed fast pyrolysis of lignocellulosic biomass.

   Associated publication:
   Hnin Yee Aye, Fabrizio Scala, Libor Stepanec, Ohn Zin Lin,
   Dagmar Juchelkova. "Mechanistic Machine Learning for Biomass Pyrolysis:
   Integrating Lignocellulosic Structure, Thermal Severity, and
   Multi-Objective Optimization for Organic Bio-Oil Yield."
   Energy Conversion and Management: X.

   Original harmonized database:
   Pascarella AE, Coppola A, Marrone S, Chirone R, Sansone C, Salatino P.
   Critical assessment of machine learning prediction of biomass pyrolysis.
   Fuel 2025;394:135000. https://doi.org/10.1016/j.fuel.2025.135000

---------------------------
FILE INFORMATION
---------------------------
7. Filename:        pyrolysis.xlsx
   Format:          Microsoft Excel (.xlsx)
   Total rows:      1,057
   Total columns:   17
   Usable rows:     413 (complete water content records)
   Excluded rows:   644 (missing water content only)
   Missing values:  Water content column only (644 of 1,057 rows)

---------------------------
COLUMN DESCRIPTIONS
---------------------------
8. Variable list:

   PROXIMATE ANALYSIS (wt%, dry basis)
   Column name              Unit    Description
   ----------------------   ------  --------------------------------
   Ash(wt%)                 wt%     Ash content of biomass feedstock
   FixedCarbon(wt%)         wt%     Fixed carbon content
   Volatiles(wt%)           wt%     Volatile matter content

   ULTIMATE ANALYSIS (wt%, dry ash-free basis)
   Column name              Unit    Description
   ----------------------   ------  --------------------------------
   C(wt%)                   wt%     Carbon content
   H(wt%)                   wt%     Hydrogen content
   O(wt%)                   wt%     Oxygen content
   N(wt%)                   wt%     Nitrogen content
   H/Ceff.(wt%)             -       Effective hydrogen-to-carbon ratio
                                    = (H - 2*O/32) / C * 12

   LIGNOCELLULOSIC COMPOSITION (wt%, dry basis)
   Column name              Unit    Description
   ----------------------   ------  --------------------------------
   Cellulose(wt%)           wt%     Cellulose content
   Hemicellulose(wt%)       wt%     Hemicellulose content
   Lignin(wt%)              wt%     Lignin content

   OPERATING CONDITIONS
   Column name                  Unit        Description               Range
   --------------------------   ----------  ------------------------  ------------
   T(C)                         degC        Final pyrolysis temp.     300 - 800
   HeatingRate(C/min)           degC/min    Nominal heating rate      5 - 700
   ParticleSize(mm)             mm          Feedstock particle size   0.10 - 3.20
   FlowRate-Nitrogen(ml/min)    mL/min      N2 carrier gas flow rate  0 - 800

   TARGET VARIABLES
   Column name              Unit    Description
   ----------------------   ------  ----------------------------------------
   bio-liquid yield(wt%)    wt%     Total bio-liquid condensate yield
                                    on dry feedstock basis
   Water content            wt%     Water content of bio-liquid condensate
                                    644 MISSING VALUES — rows excluded
                                    during preprocessing

   DERIVED VARIABLES (computed during preprocessing, not in raw file)
   Variable    Formula                              Description
   ---------   -----------------------------------  ---------------------------
   oil_org     bio_liquid - water                   Organic oil yield (wt%)
   TSI         T x ln(HR+1) / (PS + 1e-6)          Thermal Severity Index
                                                    epsilon = 1e-6 mm

---------------------------
DATA CLEANING PROCEDURE
---------------------------
9. Steps applied:
   Step 1 - Exclusion criterion:
            Rows with missing Water content values removed by listwise
            deletion. n = 644 excluded; n = 413 retained.
   Step 2 - Outlier removal: NONE applied.
   Step 3 - Imputation: NONE applied.
   Step 4 - Input features: All 16 input columns contain ZERO missing
            values across all 1,057 rows.

10. Selection bias assessment:
    Process variable distributions compared between retained (n = 413)
    and excluded (n = 644) samples:

    Variable          Retained mean   Excluded mean   Difference
    ---------------   -------------   -------------   ----------
    Temperature (C)   511.7           513.6           Negligible
    Heating rate      59.0            73.6            Minor
    Particle size     0.77 mm         0.82 mm         Negligible
    N2 flow rate      96.6 mL/min     137.1 mL/min    Moderate

    The retained dataset spans the full parameter ranges of the raw
    dataset, confirming broad coverage without systematic truncation
    at parameter extremes.

---------------------------
DESCRIPTIVE STATISTICS (retained dataset, n = 413)
---------------------------
11. Summary statistics:

    Variable                n     Mean      Median    Std       Min       Max       Skewness
    ----------------------  ----  --------  --------  --------  --------  --------  --------
    Temperature (degC)      413   511.74    500.00    85.69     300.00    800.00    0.34
    Heating rate (C/min)    413   58.98     10.00     110.55    5.00      700.00    2.86
    Particle size (mm)      413   0.77      0.64      0.47      0.10      3.20      2.01
    N2 flow rate (mL/min)   413   96.57     100.00    122.31    0.00      800.00    1.78
    TSI                     413   2875.61   2197.22   2189.25   223.97    11446.55  1.61
    Ash (wt%)               413   5.08      4.42      2.87      1.47      18.20     2.06
    Fixed carbon (wt%)      413   13.87     14.20     3.84      6.97      28.81     0.67
    Volatile matter (wt%)   413   80.53     81.22     5.29      52.61     86.89    -2.86
    C (wt%)                 413   50.24     49.21     4.90      42.09     61.87     0.69
    H (wt%)                 413   6.75      6.68      0.91      5.17      8.81      0.61
    O (wt%)                 413   39.17     40.78     7.75      21.77     49.75    -0.38
    N (wt%)                 413   3.41      2.50      2.79      0.29      8.83      0.73
    H/Ceff                  413   0.41      0.35      0.38     -0.28      1.18      0.21
    Cellulose (wt%)         413   33.21     30.66     13.14     11.76     59.99     0.35
    Hemicellulose (wt%)     413   29.74     26.89     13.20     7.90      51.32     0.27
    Lignin (wt%)            413   25.40     23.95     10.78     2.87      50.39    -0.07
    Bio-liquid yield (wt%)  413   45.07     44.29     8.53      16.60     80.70     0.20
    Water content (wt%)     413   17.11     14.44     7.37      3.89      40.01     0.85
    Organic oil yield (wt%) 413   27.97     29.00     9.72      3.60      67.80     0.17

---------------------------
BIOMASS COVERAGE
---------------------------
12. Biomass types included:
    - Woody biomass (softwood, hardwood)
    - Agricultural residues (straw, husks, stalks)
    - Energy crops
    - Waste biomass

    Compositional ranges (retained dataset):
    Cellulose:      11.76 - 59.99 wt%
    Hemicellulose:   7.90 - 51.32 wt%
    Lignin:          2.87 - 50.39 wt%

---------------------------
SHARING AND ACCESS
---------------------------
13. License:
    Creative Commons Attribution 4.0 International (CC BY 4.0)
    https://creativecommons.org/licenses/by/4.0/

14. Recommended citation:
    Hnin Yee Aye, Fabrizio Scala, Libor Stepanec, Ohn Zin Lin,
    Dagmar Juchelkova (2026). Dataset for Mechanistic Machine Learning for Biomass Pyrolysis [pyrolysis.xlsx].
    Zenodo. https://doi.org/10.5281/zenodo.19205977

15. Related publication (original database):
    Pascarella AE, Coppola A, Marrone S, Chirone R, Sansone C, Salatino P.
    Critical assessment of machine learning prediction of biomass pyrolysis.
    Fuel 2025;394:135000. https://doi.org/10.1016/j.fuel.2025.135000

---------------------------
END OF README
---------------------------
