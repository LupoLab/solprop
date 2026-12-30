A `save_field_plane` that fails while writing, as on a full disk, no longer leaves a partial file, which made the next attempt fail because the file existed.
