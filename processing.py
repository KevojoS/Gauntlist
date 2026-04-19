import csv

input_file = "serial_log_pushup2.csv"
output_file = "grouped_log_pushup2.csv"

group_size = 12
time_offset = 5.544

with open(input_file, "r") as f_in, open(output_file, "w", newline="") as f_out:
    reader = csv.reader(f_in)
    writer = csv.writer(f_out)

    header = next(reader, None)

    writer.writerow(["sample_id", "timestamp(s)"] + (header[1:] if header else []))

    sample_id = 927
    row_count = 0

    for row in reader:
        if not row:
            continue

        # parse and shift time
        raw_time = float(row[0].replace("s", ""))
        shifted_time = round(raw_time - time_offset, 3)

        writer.writerow([sample_id, shifted_time] + row[1:])

        row_count += 1

        if row_count == group_size:
            sample_id += 1
            row_count = 0

print("Done. Saved to", output_file)