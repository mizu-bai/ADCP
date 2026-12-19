#ifndef ADCP_ACPP_EXTERNAL_TYPES_H
#define ADCP_ACPP_EXTERNAL_TYPES_H
#include <stdint.h>
#include "acpp_types.h"
#include "acpp_peptide_types.h"
#define ACPP_M2_MAGIC 0x41434D32u
#define ACPP_M2_MAX_DRAWS 1024
typedef struct AcM2Header {
	uint32_t magic;
	int32_t num_cases, rotamer_cap, _pad;
	AcGridMeta grid;
	uint64_t rotamer_checksum, case_checksum;
} AcM2Header;
typedef struct AcM2Case {
	int32_t suite_tag, case_id, seed;
	int32_t start, end, mod, direction, num_draws;
	int32_t draws[ACPP_M2_MAX_DRAWS];
	AcPeptideState input, output;
	double ade[ACPP_MAX_NAA], ext_sum;
	int32_t selected_direction, _pad[3];
} AcM2Case;
typedef struct AcM2Result {
	AcPeptideState state;
	double ade[ACPP_MAX_NAA], ext_sum;
	int32_t selected_direction, _pad[3];
} AcM2Result;
#endif
