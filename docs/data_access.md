# Data access

## Dataset (not in this repository)

- Original dataset: SkinDisNet version 2, Mendeley Data,
  DOI 10.17632/yj3md44hxg.2, licensed **CC BY-NC 4.0** by its creators.
  Descriptor: Data in Brief 2025;63:112239 (doi:10.1016/j.dib.2025.112239).
  Obtain the data from Mendeley Data and use it under CC BY-NC 4.0 terms
  (attribution, non-commercial use).
- Analysed subset: 1,710 original ("Preprocessed") images, 416 patients;
  11,970 augmented derivatives excluded.
- This repository contains no images, no per-image EXIF table, and no
  patient-level prediction files. Device/date were recovered from EXIF;
  GPS coordinate values were never extracted and must not be released.
- Derived aggregate results are in `results/aggregate/`.

## Code (this repository) — different licence

- The code in this repository is released under the **MIT License**
  (see `../LICENSE`). That licence covers this repository's code only; it
  does **not** apply to, and does not relicense, the SkinDisNet dataset,
  which remains CC BY-NC 4.0. Third-party dependencies keep their own
  licences; ImageNet-pretrained weights are downloaded from torchvision and
  are not redistributed here.
