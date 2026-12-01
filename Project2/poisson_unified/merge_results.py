#!/usr/bin/env python3
"""Merge result.csv files without losing their header, precision or provenance."""
import argparse
import csv
from pathlib import Path
from benchmark_reporting import CSV_FIELDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sources=sorted(p for p in args.results_dir.rglob('result.csv') if p.resolve()!=args.output.resolve())
    if not sources:
        parser.error('No result.csv files found')
    rows=[]
    for source in sources:
        with source.open(newline='',encoding='utf-8') as stream:
            reader=csv.DictReader(stream)
            if tuple(reader.fieldnames or ())!=CSV_FIELDS:
                parser.error(f'Incompatible CSV schema: {source}')
            rows.extend(reader)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Merged {len(rows)} runs from {len(sources)} files into {args.output}')


if __name__=='__main__':
    main()
