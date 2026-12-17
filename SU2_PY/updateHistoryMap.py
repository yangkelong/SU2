#!/usr/bin/env python

## \file updateHistoryMap.py
#  \brief Python script for updating the historyMap.py file.
#  \author T. Albring
#  \version 8.6.0 "Harrier"
#
# SU2 Project Website: https://su2code.github.io
#
# The SU2 Project is maintained by the SU2 Foundation
# (http://su2foundation.org)
#
# Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
#
# SU2 is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 2.1 of the License, or (at your option) any later version.
#
# SU2 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with SU2. If not, see <http://www.gnu.org/licenses/>.
import os
import pprint
import re

su2_home = os.environ["SU2_HOME"]

fileList = [
    "CFlowOutput.cpp",
    "CFlowIncOutput.cpp",
    "CFlowCompOutput.cpp",
    "CHeatOutput.cpp",
    "CFlowCompFEMOutput.cpp",
    "CElasticityOutput.cpp",
    "CAdjFlowOutput.cpp",
    "CAdjHeatOutput.cpp",
    "CAdjFlowIncOutput.cpp",
    "CAdjFlowCompOutput.cpp",
    "CAdjElasticityOutput.cpp",
]

fileList = [os.path.join(su2_home, "SU2_CFD/src/output/" + i) for i in fileList]


def parse_output(files):
    outputFields = dict()

    for file in files:
        print("Parsing " + file)
        with open(file) as stream:
            source = re.sub(r"^\s*//.*$", "", stream.read(), flags=re.M)

        # Read complete calls, including wrapped descriptions and field types.
        for args in re.findall(r'\bAddHistoryOutput\(\s*(".*?)\);', source, re.S):
            name, header, _, group, description = args.split(",", 4)
            # The static map uses the first index for runtime-indexed material sensitivities.
            if name.endswith('" + iVarS'):
                name = name.replace('" + iVarS', '0"')
                header = header.split('" + iVarS')[0] + '0]"'
            text, sep, field_type = description.rpartition(",")
            if sep and field_type.strip().startswith("HistoryFieldType::"):
                description = text
                kind = field_type.split("::")[1].strip()
            else:
                kind = "DEFAULT"
            outputFields[name.strip(' ()"\n')] = {
                "HEADER": header.strip(' ()"\n'),
                "GROUP": group.strip(' ()"\n'),
                "DESCRIPTION": description.strip(' ()"\n'),
                "TYPE": kind,
            }

        # ForEachVolumeResidual enumerates every dimension and turbulence model.
        for name, label in re.findall(r'\bvolumeField\(\s*"([^"]+)",\s*"([^"]+)"', source):
            outputFields[name] = {
                "HEADER": f"relVol[{label}]",
                "GROUP": "RMS_RES_PER_VOLUME",
                "DESCRIPTION": f"Log10 RMS of {label} residual per volume relative to the first iterate.",
                "TYPE": "AUTO_RESIDUAL",
            }

    addedOutputFields = dict()

    for field in outputFields:
        if outputFields[field]["TYPE"] == "COEFFICIENT":
            curOutputField = dict()
            name = "D_" + field
            curOutputField["HEADER"] = "d[" + outputFields[field]["HEADER"] + "]"
            curOutputField["GROUP"] = "D_" + outputFields[field]["GROUP"]
            curOutputField["TYPE"] = "D_COEFFICIENT"
            curOutputField["DESCRIPTION"] = "Derivative value"
            addedOutputFields[name] = curOutputField

            name = "TAVG_" + field
            curOutputField = dict()
            curOutputField["HEADER"] = "tavg[" + outputFields[field]["HEADER"] + "]"
            curOutputField["GROUP"] = "TAVG_" + outputFields[field]["GROUP"]
            curOutputField["TYPE"] = "TAVG_COEFFICIENT"
            curOutputField["DESCRIPTION"] = "weighted time average value"
            addedOutputFields[name] = curOutputField

            name = "TAVG_D_" + field
            curOutputField = dict()
            curOutputField["HEADER"] = "dtavg[" + outputFields[field]["HEADER"] + "]"
            curOutputField["GROUP"] = "TAVG_D_" + outputFields[field]["GROUP"]
            curOutputField["TYPE"] = "TAVG_D_COEFFICIENT"
            curOutputField["DESCRIPTION"] = "weighted time average derivative value"
            addedOutputFields[name] = curOutputField

    outputFields.update(addedOutputFields)
    f = open(os.path.join(su2_home, "SU2_PY/SU2/io/historyMap.py"), "w")
    f.write("history_header_map = ")
    pprint.pprint(outputFields, f)
    f.close()


parse_output(fileList)
