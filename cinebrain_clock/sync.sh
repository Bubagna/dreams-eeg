#!/bin/bash
rsync -a --exclude results --exclude PAGE_DRAFT.md ~/dev/dreams/cinebrain_clock/ spark:dreams/cinebrain_clock/
