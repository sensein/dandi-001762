"""Table of the sections by sample number, with the flags of the ten groups.

order            by sample number, the Nissl section before the tracer section with the same number
order_by_images  the same, but each of the ten groups in the order that the images suggest

A section with two rows (Nissl 40: cerebrum and hindbrain) has the same number in both.

Reads   ../out/sections.tsv (from sections_table.py), order_groups.tsv (from order_groups.py), order_state.py
Writes  ../out/sections_in.tsv, which full_run.sh and store21.py read
"""
import csv

from order_state import G as GROUPS

PARTS = ['cerebrum', 'hindbrain', 'medulla', 'loose pieces']
COLUMNS = ['order', 'series', 'sample_id', 'section', 'part', 'pieces', 'order_by_images', 'flag', 'verdict', 'picture']


def letter(series):
    """The letter that order_state.py uses for a series."""
    return 'N' if series == 'Nissl' else 'F'


def number_order(sections):
    """All sections by number, Nissl first."""
    return sorted(sections, key=lambda section: (section[1], section[0] == 'F'))


def image_order(by_number):
    """The sections of each series change places among themselves, as the images suggest."""
    result = list(by_number)
    for series in 'NF':
        places = [i for i, section in enumerate(by_number) if section[0] == series]
        numbers = [by_number[i][1] for i in places]
        for name, (group_series, before, after) in GROUPS.items():
            if group_series != series or name == 'N45-47':
                continue
            slots = sorted(numbers.index(number) for number in before)
            for slot, number in zip(slots, after):
                numbers[slot] = number
        if series == 'N':
            moved = [45, 46, 47]      # these three go behind Nissl 56
            numbers = [number for number in numbers if number not in moved]
            behind = numbers.index(56) + 1
            numbers[behind:behind] = moved
        for place, number in zip(places, numbers):
            result[place] = (series, number)
    return result


def main():
    with open('../out/sections.tsv') as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    with open('../out/order_groups.tsv') as file:
        verdicts = {row['group']: row['verdict'] for row in csv.DictReader(file, delimiter='\t')}
    if 'sample-c19s29' not in [row['sample_id'] for row in rows]:
        # only in bright field, so the order tests do not have it
        rows.append(dict(series='tracer', sample_id='sample-c19s29', section='29', part='cerebrum', pieces='W'))

    sections = {(letter(row['series']), int(row['section'])) for row in rows}
    by_number = number_order(sections)
    by_images = image_order(by_number)
    group_of = {(series, number): name for name, (series, before, after) in GROUPS.items() for number in before}

    table = []
    for row in rows:
        section = (letter(row['series']), int(row['section']))
        new = {column: row.get(column, '') for column in COLUMNS}
        new['order'] = by_number.index(section) + 1
        new['order_by_images'] = by_images.index(section) + 1
        new['flag'] = 'no place' if row['part'] == 'loose pieces' else ''
        new['verdict'] = ''
        new['picture'] = ''
        if section in group_of:
            name = group_of[section]
            new['flag'] = 'order'
            new['verdict'] = verdicts[name]
            new['picture'] = 'template_' + name.replace('/', '-') + '.png'
        table.append(new)
    table.sort(key=lambda row: (row['order'], PARTS.index(row['part'])))

    with open('../out/sections_in.tsv', 'w') as file:
        writer = csv.DictWriter(file, COLUMNS, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    print(len(table), 'rows,', len(sections), 'sections,', sum(row['flag'] == 'order' for row in table), 'with the order in question')


if __name__ == '__main__':
    main()
