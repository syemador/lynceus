"""Modeled Modbus/TCP control network of the simulated C-Town plant.

The SCADA server polls every PLC, PLCs pass tank levels to each other, an engineering
workstation can write setpoints and commands, and an adversary-in-the-middle host can relay or
rewrite traffic. `registers` maps every plant reading to a PLC register, `params` holds loss,
delay and the polling period, `views` decides what each observer sees of a case week, `render`
writes the PLC-side and SCADA-side packet captures, and `wire` turns parsed captures into
evidence records and the historian that SCADA keeps.
"""
