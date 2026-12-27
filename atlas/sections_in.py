"""Table of the sections in number order, with the flags of the ten groups.

Reads   ../out/sections.tsv (sections_table.py, then order_groups.py) and the groups in order_state.py
Writes  ../out/sections_in.tsv, which full_run.sh and store21.py read
"""
import csv

from order_state import G as GROUPS

VERDICT = {'F50/51': 'good', 'F54/55': 'weak', 'F59/60': 'strong', 'F66': 'strong', 'N41/42': 'strong',
           'N43/44': 'strong', 'N45-47': 'strong', 'N51-55': 'good', 'N69': 'strong', 'N73/74': 'weak'}


def add_tracer_29(rows):
    """Tracer 29 exists only in bright field, so the order tests do not have it. It goes behind Nissl 29."""
    names = [row['sample_id'] for row in rows]
    if 'sample-c19s29' in names:
        return
    nissl_29 = names.index('sample-c09s29')
    position = int(rows[nissl_29]['order']) + 1
    for row in rows:
        for column in ('order', 'order_by_images'):
            if row[column] and int(row[column]) >= position:
                row[column] = str(int(row[column]) + 1)
    new = dict.fromkeys(rows[0], '')
    new.update(series='tracer', sample_id='sample-c19s29', section='29', part='cerebrum', pieces='W')
    new.update(order=str(position), order_by_images=str(position))
    rows.insert(nissl_29 + 1, new)


def swap_places(rows, first, second):
    """Two neighbors of different series change places in both orders."""
    names = [row['sample_id'] for row in rows]
    a = names.index(first)
    b = names.index(second)
    for column in ('order', 'order_by_images'):
        rows[a][column], rows[b][column] = rows[b][column], rows[a][column]
    rows[a], rows[b] = rows[b], rows[a]


def flag_groups(rows):
    """Every section of a group gets the flag, also those that keep their place in both orders."""
    for name, (series, by_number, by_images) in GROUPS.items():
        for row in rows:
            row_series = 'N' if row['series'] == 'Nissl' else 'F'
            if row_series == series and int(row['section']) in by_number:
                row['flag'] = 'order'
                row['verdict'] = VERDICT[name]
                row['picture'] = 'template_' + name.replace('/', '-') + '.png'


if __name__ == '__main__':
    with open('../out/sections.tsv') as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    rows = [{key: value for key, value in row.items() if key != 'views_against_number'} for row in rows]
    add_tracer_29(rows)
    names = [row['sample_id'] for row in rows]
    if names.index('sample-c09s31') < names.index('sample-c19s30'):
        swap_places(rows, 'sample-c09s31', 'sample-c19s30')
    flag_groups(rows)
    orders = [int(row['order']) for row in rows if row['order']]
    assert orders == list(range(1, len(orders) + 1))
    with open('../out/sections_in.tsv', 'w') as file:
        writer = csv.DictWriter(file, rows[0].keys(), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'sections,', sum(row['flag'] == 'order' for row in rows), 'with the order in question')
