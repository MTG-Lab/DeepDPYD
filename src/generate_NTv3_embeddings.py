#!/usr/bin/env python3

"""
Generate NTv3 post-trained embeddings for genomic variants.

For each variant, a 999,936 bp DNA sequence is retrieved from the
hg38 human genome assembly using the UCSC Genome Browser API.

NTv3 embeddings are generated at the variant position for both the
reference (REF) and alternate (ALT) sequences.

The final variant embedding is calculated as:

    delta_embedding = REF_embedding - ALT_embedding

This script is designed for single-nucleotide variants (SNVs).
"""


# ============================================================
# Import libraries
# ============================================================

import argparse
import gc
import json

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

from requests.adapters import HTTPAdapter
from transformers import AutoTokenizer, AutoModel
from urllib3.util.retry import Retry


# ============================================================
# Default settings
# ============================================================

DEFAULT_INPUT_FILE = (
    "data/Final_DPYD_variant_data_REF_ALT_NT3_pre_train_embed.csv"
)

DEFAULT_METADATA_FILE = (
    "results/Final_DPYD_variant_ALL_NTv3_data.csv"
)

DEFAULT_EMBEDDING_FILE = (
    "results/DPYD_NTv3_post_train_embeddings.npz"
)

DEFAULT_CHECKPOINT_FILE = (
    "results/NTv3_post_train_checkpoint.jsonl"
)


MODEL_NAME = "InstaDeepAI/NTv3_650M_post"

SPECIES = "human"
ASSEMBLY = "hg38"
DEFAULT_CHROM = "chr1"

POSITION_COLUMN = "POS"
REF_COLUMN = "REF"
ALT_COLUMN = "ALT"

WINDOW_SIZE = 999_936

REQUEST_TIMEOUT = 60
CLEANUP_INTERVAL = 50
SEED = 42


UCSC_CHROM_URL = (
    "https://api.genome.ucsc.edu/list/chromosomes"
)

UCSC_SEQUENCE_URL = (
    "https://api.genome.ucsc.edu/getData/sequence"
)


# ============================================================
# UCSC Genome Browser functions
# ============================================================

def create_http_session():

    """
    Create a requests session with retry handling.
    """

    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"])
    )

    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


def normalize_chromosome(chrom):

    """
    Convert chromosome values to UCSC chromosome format.

    Examples:
        1      -> chr1
        "1"    -> chr1
        "chr1" -> chr1
    """

    if pd.isna(chrom):
        return DEFAULT_CHROM

    if isinstance(chrom, (int, np.integer)):
        chrom = str(int(chrom))

    elif isinstance(chrom, (float, np.floating)) and chrom.is_integer():
        chrom = str(int(chrom))

    else:
        chrom = str(chrom).strip()

    if chrom.lower().startswith("chr"):
        return chrom

    return "chr" + chrom


def get_chrom_size(
    session,
    assembly,
    chrom,
    chrom_size_cache
):

    """
    Get chromosome length from the UCSC Genome Browser API.
    """

    cache_key = (assembly, chrom)

    if cache_key in chrom_size_cache:
        return chrom_size_cache[cache_key]

    response = session.get(
        UCSC_CHROM_URL,
        params={"genome": assembly},
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    chromosome_data = response.json()["chromosomes"]

    for chromosome, chromosome_length in chromosome_data.items():

        chrom_size_cache[(assembly, chromosome)] = int(
            chromosome_length
        )

    if cache_key not in chrom_size_cache:

        raise ValueError(
            f"{chrom} was not found in the {assembly} assembly."
        )

    return chrom_size_cache[cache_key]


def get_sequence_window(
    session,
    assembly,
    chrom,
    position,
    window_size,
    chrom_size_cache
):

    """
    Retrieve the genomic sequence surrounding a variant.

    Variant positions are expected to use 1-based genomic coordinates.
    UCSC sequence coordinates use 0-based half-open coordinates.
    """

    # Convert genomic position from 1-based to 0-based
    position_0based = int(position) - 1

    if position_0based < 0:

        raise ValueError(
            f"Invalid genomic position: {position}"
        )


    chrom_size = get_chrom_size(
        session=session,
        assembly=assembly,
        chrom=chrom,
        chrom_size_cache=chrom_size_cache
    )


    if window_size > chrom_size:

        raise ValueError(
            f"Window size ({window_size:,}) is larger than "
            f"{chrom} ({chrom_size:,} bp)."
        )


    # Position the variant in the middle of the input sequence
    variant_center = (window_size - 1) // 2

    region_start = position_0based - variant_center


    # Prevent the window from extending outside the chromosome
    region_start = max(
        0,
        min(
            region_start,
            chrom_size - window_size
        )
    )

    region_end = region_start + window_size


    url = (
        f"{UCSC_SEQUENCE_URL}"
        f"?genome={assembly};"
        f"chrom={chrom};"
        f"start={region_start};"
        f"end={region_end}"
    )


    response = session.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    sequence_data = response.json()


    if "dna" not in sequence_data:

        raise RuntimeError(
            "DNA sequence was not returned by the UCSC API."
        )


    sequence = sequence_data["dna"].upper()


    if len(sequence) != window_size:

        raise RuntimeError(
            f"Expected {window_size:,} bp but received "
            f"{len(sequence):,} bp."
        )


    variant_index = position_0based - region_start


    if variant_index < 0 or variant_index >= len(sequence):

        raise RuntimeError(
            "Variant position falls outside the genomic sequence."
        )


    return (
        sequence,
        variant_index,
        region_start,
        region_end
    )


# ============================================================
# Load NTv3
# ============================================================

def load_NTv3(
    model_name,
    species,
    device
):

    """
    Load the NTv3 tokenizer and model.
    """

    print(f"Loading NTv3 model: {model_name}")


    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )


    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model = model.to(device)

    model.eval()


    # Encode species information required by NTv3
    species_ids = model.encode_species(
        [species]
    )

    if isinstance(species_ids, torch.Tensor):

        species_ids = species_ids.to(device)


    return (
        tokenizer,
        model,
        species_ids
    )


# ============================================================
# Generate NTv3 embedding
# ============================================================

def generate_variant_embedding(
    sequence,
    variant_index,
    tokenizer,
    model,
    species_ids,
    device
):

    """
    Generate the NTv3 embedding at the variant position.
    """

    batch = tokenizer(
        [sequence],
        add_special_tokens=False,
        padding=False,
        return_tensors="pt"
    )


    # Move tokenizer output to GPU
    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }


    if batch["input_ids"].shape[1] <= variant_index:

        raise RuntimeError(
            "Tokenized sequence is shorter than the "
            "requested variant position."
        )


    with torch.inference_mode():

        output = model(
            input_ids=batch["input_ids"],
            output_hidden_states=False,
            species_ids=species_ids
        )


        embedding = (
            output.embedding[0, variant_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )


    del batch
    del output


    return embedding


# ============================================================
# Checkpoint functions
# ============================================================

def load_checkpoint(checkpoint_file):

    """
    Load previously generated embeddings from the checkpoint file.
    """

    checkpoint_file = Path(checkpoint_file)

    records = {}


    if not checkpoint_file.exists():
        return records


    with checkpoint_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue


            record = json.loads(line)

            records[int(record["index"])] = record


    return records


def save_checkpoint(
    checkpoint_file,
    record
):

    """
    Save one completed variant to the checkpoint file.
    """

    checkpoint_file = Path(checkpoint_file)

    checkpoint_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    with checkpoint_file.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(record) + "\n"
        )

        file.flush()


# ============================================================
# Convert checkpoint records to arrays
# ============================================================

def checkpoint_to_arrays(
    records,
    number_variants
):

    """
    Convert checkpoint embeddings into NumPy arrays.
    """

    if len(records) == 0:

        raise RuntimeError(
            "No embeddings were successfully generated."
        )


    first_record = next(
        iter(records.values())
    )

    embedding_size = len(
        first_record["ref_embedding"]
    )


    REF_embeddings = np.full(
        (
            number_variants,
            embedding_size
        ),
        np.nan,
        dtype=np.float64
    )


    ALT_embeddings = np.full(
        (
            number_variants,
            embedding_size
        ),
        np.nan,
        dtype=np.float64
    )


    for index, record in records.items():

        REF_embedding = np.asarray(
            record["ref_embedding"],
            dtype=np.float64
        )

        ALT_embedding = np.asarray(
            record["alt_embedding"],
            dtype=np.float64
        )


        REF_embeddings[index] = REF_embedding

        ALT_embeddings[index] = ALT_embedding


    # Calculate REF - ALT embedding
    delta_embeddings = (
        REF_embeddings - ALT_embeddings
    )


    return (
        REF_embeddings,
        ALT_embeddings,
        delta_embeddings
    )


# ============================================================
# Generate embeddings for all variants
# ============================================================

def generate_embeddings(
    input_file,
    output_metadata_file,
    output_embedding_file,
    checkpoint_file,
    model_name=MODEL_NAME,
    species=SPECIES,
    assembly=ASSEMBLY,
    default_chrom=DEFAULT_CHROM,
    chrom_column=None,
    window_size=WINDOW_SIZE
):

    """
    Generate REF, ALT, and REF - ALT NTv3 embeddings
    for all variants in the input dataset.
    """


    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    Path(output_metadata_file).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(output_embedding_file).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(checkpoint_file).parent.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Check sequence length
    # --------------------------------------------------------

    if window_size % 128 != 0:

        raise ValueError(
            "NTv3 input window size must be divisible by 128."
        )


    # --------------------------------------------------------
    # Load variant data
    # --------------------------------------------------------

    variant_data = pd.read_csv(
        input_file
    )


    required_columns = {
        POSITION_COLUMN,
        REF_COLUMN,
        ALT_COLUMN
    }


    missing_columns = (
        required_columns
        - set(variant_data.columns)
    )


    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )


    print(
        f"Loaded {len(variant_data):,} variants "
        f"from {input_file}"
    )


    # --------------------------------------------------------
    # Identify chromosome column
    # --------------------------------------------------------

    if chrom_column is None:

        possible_chrom_columns = [
            "CHROM",
            "Chr",
            "Chromosome",
            "chrom",
            "chr"
        ]


        for column in possible_chrom_columns:

            if column in variant_data.columns:

                chrom_column = column

                break


    print(
        "Chromosome source:",
        chrom_column
        if chrom_column is not None
        else default_chrom
    )


    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    records = load_checkpoint(
        checkpoint_file
    )


    print(
        f"Checkpoint contains "
        f"{len(records):,} completed variants."
    )


    # --------------------------------------------------------
    # Check checkpoint against current input data
    # --------------------------------------------------------

    for index, record in records.items():

        if index >= len(variant_data):

            raise RuntimeError(
                f"Checkpoint row {index} is outside "
                "the current dataset."
            )


        row = variant_data.iloc[index]


        if chrom_column is not None:

            chrom = normalize_chromosome(
                row[chrom_column]
            )

        else:

            chrom = default_chrom


        position = int(
            row[POSITION_COLUMN]
        )

        REF = str(
            row[REF_COLUMN]
        ).upper().strip()

        ALT = str(
            row[ALT_COLUMN]
        ).upper().strip()


        checkpoint_matches = (

            record["chrom"] == chrom

            and int(record["position"]) == position

            and record["ref"].upper() == REF

            and record["alt"].upper() == ALT

        )


        if not checkpoint_matches:

            raise RuntimeError(
                f"Checkpoint row {index} does not match "
                "the current input dataset."
            )


    # --------------------------------------------------------
    # Identify variants that still require embeddings
    # --------------------------------------------------------

    remaining_variants = [

        index

        for index in range(
            len(variant_data)
        )

        if index not in records

    ]


    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    if len(remaining_variants) > 0:


        # Select GPU if available
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )


        print(
            f"Using device: {device}"
        )


        # Set random seed
        torch.manual_seed(SEED)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(
                SEED
            )


        # Load model
        tokenizer, model, species_ids = load_NTv3(
            model_name=model_name,
            species=species,
            device=device
        )


        # Create UCSC API session
        session = create_http_session()


        # Store chromosome lengths
        chrom_size_cache = {}


        # ----------------------------------------------------
        # Loop through variants
        # ----------------------------------------------------

        for count, index in enumerate(
            remaining_variants,
            start=1
        ):


            row = variant_data.iloc[index]


            if chrom_column is not None:

                chrom = normalize_chromosome(
                    row[chrom_column]
                )

            else:

                chrom = default_chrom


            position = int(
                row[POSITION_COLUMN]
            )

            REF = str(
                row[REF_COLUMN]
            ).upper().strip()

            ALT = str(
                row[ALT_COLUMN]
            ).upper().strip()


            try:


                # --------------------------------------------
                # Check variant type
                # --------------------------------------------

                if len(REF) != 1 or len(ALT) != 1:

                    raise ValueError(
                        "Only SNVs are supported. "
                        f"Received {REF}>{ALT}."
                    )


                # --------------------------------------------
                # Retrieve hg38 genomic sequence
                # --------------------------------------------

                (
                    REF_sequence,
                    variant_index,
                    region_start,
                    region_end

                ) = get_sequence_window(

                    session=session,
                    assembly=assembly,
                    chrom=chrom,
                    position=position,
                    window_size=window_size,
                    chrom_size_cache=chrom_size_cache

                )


                # --------------------------------------------
                # Confirm reference nucleotide
                # --------------------------------------------

                genome_REF = (
                    REF_sequence[
                        variant_index
                    ]
                )


                if genome_REF != REF:

                    raise ValueError(
                        f"Reference allele mismatch. "
                        f"Dataset REF={REF}, "
                        f"{assembly} REF={genome_REF}."
                    )


                # --------------------------------------------
                # Generate REF embedding
                # --------------------------------------------

                REF_embedding = generate_variant_embedding(

                    sequence=REF_sequence,
                    variant_index=variant_index,
                    tokenizer=tokenizer,
                    model=model,
                    species_ids=species_ids,
                    device=device

                )


                # --------------------------------------------
                # Generate ALT sequence
                # --------------------------------------------

                ALT_sequence = (

                    REF_sequence[:variant_index]

                    + ALT

                    + REF_sequence[
                        variant_index + 1:
                    ]

                )


                # --------------------------------------------
                # Generate ALT embedding
                # --------------------------------------------

                ALT_embedding = generate_variant_embedding(

                    sequence=ALT_sequence,
                    variant_index=variant_index,
                    tokenizer=tokenizer,
                    model=model,
                    species_ids=species_ids,
                    device=device

                )


                # --------------------------------------------
                # Save variant checkpoint
                # --------------------------------------------

                record = {

                    "index": int(index),

                    "chrom": chrom,

                    "position": position,

                    "ref": REF,

                    "alt": ALT,

                    "region_start": int(
                        region_start
                    ),

                    "region_end": int(
                        region_end
                    ),

                    "variant_index": int(
                        variant_index
                    ),

                    "ref_embedding":
                        REF_embedding.tolist(),

                    "alt_embedding":
                        ALT_embedding.tolist()

                }


                save_checkpoint(
                    checkpoint_file,
                    record
                )


                records[index] = record


                print(
                    f"[{count}/"
                    f"{len(remaining_variants)}] "
                    f"row={index} "
                    f"{chrom}:{position} "
                    f"{REF}>{ALT}"
                )


            except Exception as error:


                print(
                    f"FAILED row={index} "
                    f"{chrom}:{position} "
                    f"{REF}>{ALT}: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )


            # -----------------------------------------------
            # Periodically clear memory
            # -----------------------------------------------

            if count % CLEANUP_INTERVAL == 0:

                gc.collect()

                if device.type == "cuda":

                    torch.cuda.empty_cache()


        # ----------------------------------------------------
        # Clean up
        # ----------------------------------------------------

        session.close()

        del model
        del tokenizer
        del species_ids

        gc.collect()


        if device.type == "cuda":

            torch.cuda.empty_cache()


    else:

        print(
            "All variants are already present "
            "in the checkpoint."
        )


    # ========================================================
    # Convert embeddings to NumPy arrays
    # ========================================================

    (
        REF_embeddings,
        ALT_embeddings,
        delta_embeddings

    ) = checkpoint_to_arrays(

        records=records,
        number_variants=len(
            variant_data
        )

    )


    # ========================================================
    # Save metadata
    # ========================================================

    variant_data = (
        variant_data.copy()
    )


    variant_data[
        "NTv3_embedding_index"
    ] = np.arange(
        len(variant_data)
    )


    variant_data[
        "NTv3_embedding_available"
    ] = [

        index in records

        for index in range(
            len(variant_data)
        )

    ]


    variant_data.to_csv(
        output_metadata_file,
        index=False
    )


    # ========================================================
    # Save embeddings
    # ========================================================

    np.savez_compressed(

        output_embedding_file,

        REF_NT3_post_train_embed=(
            REF_embeddings
        ),

        ALT_NT3_post_train_embed=(
            ALT_embeddings
        ),

        delta_post_train_embed=(
            delta_embeddings
        )

    )


    # ========================================================
    # Check that all variants were completed
    # ========================================================

    missing_embeddings = np.flatnonzero(

        ~variant_data[
            "NTv3_embedding_available"
        ].to_numpy()

    )


    print(
        f"\nMetadata saved to: "
        f"{output_metadata_file}"
    )

    print(
        f"Embeddings saved to: "
        f"{output_embedding_file}"
    )

    print(
        f"REF embedding shape: "
        f"{REF_embeddings.shape}"
    )

    print(
        f"ALT embedding shape: "
        f"{ALT_embeddings.shape}"
    )

    print(
        f"Delta embedding shape: "
        f"{delta_embeddings.shape}"
    )


    if len(missing_embeddings) > 0:

        raise RuntimeError(
            f"{len(missing_embeddings)} variants "
            "are missing embeddings. "
            "Re-run the script to retry the failed variants."
        )


    return (
        variant_data,
        REF_embeddings,
        ALT_embeddings,
        delta_embeddings
    )


# ============================================================
# Command-line arguments
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(

        description=(
            "Generate NTv3 REF, ALT, and "
            "ALT - REF variant embeddings."
        )

    )


    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE
    )

    parser.add_argument(
        "--output-metadata",
        type=Path,
        default=DEFAULT_METADATA_FILE
    )

    parser.add_argument(
        "--output-embeddings",
        type=Path,
        default=DEFAULT_EMBEDDING_FILE
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_FILE
    )

    parser.add_argument(
        "--model-name",
        default=MODEL_NAME
    )

    parser.add_argument(
        "--species",
        default=SPECIES
    )

    parser.add_argument(
        "--assembly",
        default=ASSEMBLY
    )

    parser.add_argument(
        "--default-chrom",
        default=DEFAULT_CHROM
    )

    parser.add_argument(
        "--chrom-column",
        default=None
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=WINDOW_SIZE
    )


    return parser.parse_args()


# ============================================================
# Run script
# ============================================================

if __name__ == "__main__":

    args = parse_arguments()


    generate_embeddings(

        input_file=args.input,

        output_metadata_file=(
            args.output_metadata
        ),

        output_embedding_file=(
            args.output_embeddings
        ),

        checkpoint_file=(
            args.checkpoint
        ),

        model_name=args.model_name,

        species=args.species,

        assembly=args.assembly,

        default_chrom=(
            args.default_chrom
        ),

        chrom_column=(
            args.chrom_column
        ),

        window_size=(
            args.window_size
        )

    )