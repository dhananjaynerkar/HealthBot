# Disease Cards

This project currently uses local DDXPlus condition metadata as the grounded
condition-card source for MedGemma formatting.

No external disease-card prose is stored here yet. That is intentional: adding
plain-language disease descriptions should only be done from cited, reviewed
sources. Until then, `utils/grounded_generator.py` passes condition names,
severity output, evidence, and classifier predictions only.
