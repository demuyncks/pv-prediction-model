import argparse

from data_wrangling.data_cleaner import clean_data
from data_wrangling.data_combiner import combine_data


def main():
    parser = argparse.ArgumentParser(description="Build the PV dataset (data/combined/pv_pred_data.csv)")
    parser.add_argument("--download", action="store_true",
                        help="download the missing weather and radiation files first (existing files are kept)")
    args = parser.parse_args()

    if args.download:
        # Imported here so the API packages are only needed when downloading
        from data_wrangling.data_collector import collect_data
        collect_data()

    print("Cleaning ...")
    clean_data()

    print("Combining ...")
    combine_data()


if __name__ == "__main__":
    main()
